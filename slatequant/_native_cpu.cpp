#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <new>
#include <vector>

#include "_cpu_min_offset.h"
#include "_cpu_quantize.h"
#include "_cpu_sparse_row.h"

namespace {

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
constexpr bool ArmDotProd = true;
#else
constexpr bool ArmDotProd = false;
#endif
constexpr int MaxRows = ArmDotProd ? 128 : 16;

class Buffer {
 public:
  Buffer() = default;
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() {
    if (acquired_) {
      PyBuffer_Release(&view_);
    }
  }

  template <typename T>
  bool acquire(PyObject *value, const char *name, char format,
               std::initializer_list<Py_ssize_t> shape, bool writable = false) {
    const int flags =
        PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0);
    if (PyObject_GetBuffer(value, &view_, flags) < 0) {
      return false;
    }
    acquired_ = true;
    if (view_.buf == nullptr || view_.format == nullptr ||
        view_.format[0] != format || view_.format[1] != '\0' ||
        view_.itemsize != Py_ssize_t(sizeof(T)) || view_.shape == nullptr ||
        view_.ndim != int(shape.size()) || view_.suboffsets != nullptr ||
        !PyBuffer_IsContiguous(&view_, 'C') || (writable && view_.readonly)) {
      return invalid(name);
    }
    auto bytes = Py_ssize_t(sizeof(T));
    int axis = 0;
    for (const auto size : shape) {
      if (size <= 0 || view_.shape[axis++] != size ||
          size > PY_SSIZE_T_MAX / bytes) {
        return invalid(name);
      }
      bytes *= size;
    }
    start_ = reinterpret_cast<std::uintptr_t>(view_.buf);
    if (view_.len != bytes || start_ % alignof(T) ||
        std::uintptr_t(bytes) >
            std::numeric_limits<std::uintptr_t>::max() - start_) {
      return invalid(name);
    }
    stop_ = start_ + std::uintptr_t(bytes);
    return true;
  }

  bool overlaps(const Buffer &other) const {
    return acquired_ && other.acquired_ && start_ < other.stop_ &&
           other.start_ < stop_;
  }

  template <typename T>
  T *data() const {
    return static_cast<T *>(view_.buf);
  }

 private:
  static bool invalid(const char *name) {
    PyErr_Format(PyExc_ValueError, "%s has an invalid buffer shape or format",
                 name);
    return false;
  }

  Py_buffer view_{};
  bool acquired_ = false;
  std::uintptr_t start_ = 0;
  std::uintptr_t stop_ = 0;
};

struct SequenceRef {
  PyObject *value = nullptr;
  ~SequenceRef() { Py_XDECREF(value); }
  bool acquire(PyObject *source, const char *message) {
    value = PySequence_Fast(source, message);
    return value != nullptr;
  }
  Py_ssize_t size() const { return PySequence_Fast_GET_SIZE(value); }
  PyObject *item(Py_ssize_t index) const {
    return PySequence_Fast_GET_ITEM(value, index);
  }
};

template <typename T>
class ScratchBuffer {
 public:
  void ensure(std::size_t count) {
    if (count > capacity_) {
      data_.reset(new T[count]);
      capacity_ = count;
    }
  }
  T *data() const { return data_.get(); }

 private:
  std::unique_ptr<T[]> data_;
  std::size_t capacity_ = 0;
};

struct ScratchBuffers {
  ScratchBuffer<std::uint8_t> codes;
  ScratchBuffer<float> steps;
  ScratchBuffer<float> minimums;
  ScratchBuffer<std::int32_t> zero_points;
};

ScratchBuffers &scratch_buffers() {
  thread_local ScratchBuffers buffers;
  return buffers;
}

bool raw_residual_columns(const Buffer &mask, Py_ssize_t inputs,
                          Py_ssize_t width,
                          slatequant::cpu::ZeroedColumns &residuals) {
  if (width > slatequant::cpu::MaxZeroedGroupWidth) {
    PyErr_SetString(PyExc_ValueError,
                    "Activation residual geometry is invalid");
    return false;
  }
  const auto *keep = mask.data<const std::uint8_t>();
  for (std::size_t column = 0; column < std::size_t(inputs); ++column) {
    if (keep[column]) {
      continue;
    }
    if (residuals.count == residuals.positions.size()) {
      PyErr_SetString(PyExc_ValueError,
                      "Activation residual geometry is invalid");
      return false;
    }
    residuals.positions[residuals.count++] = column;
  }
  return true;
}

template <bool Affine, bool Packed, int Bits>
inline void quantize_raw_groups(
    const slatequant::cpu::ActivationQuantization &grouping,
    const slatequant::cpu::ZeroedColumns *residuals) {
  if (residuals != nullptr) {
    slatequant::cpu::quantize_rows<Affine, Packed, Bits, true>(grouping,
                                                               residuals);
  } else {
    slatequant::cpu::quantize_rows<Affine, Packed, Bits>(grouping);
  }
}

template <bool PackedWeight, bool Sparse = false>
PyObject *project_row(PyObject *, PyObject *arguments) {
  PyObject *activations, *weights, *activation_scales, *weight_scales;
  PyObject *zero_points, *minimums, *out;
  PyObject *masks = Py_None;
  Py_ssize_t inputs, outputs, groups, width;
  Py_ssize_t rows = 1;
  int activation_bits;
  int out_float = 0;
  int parsed;
  if constexpr (Sparse) {
    const char *format =
        PackedWeight ? "OOOOOOOOnnnni|ni:project_sparse_w4_row"
                     : "OOOOOOOOnnnni|ni:project_sparse_w8_row";
    parsed = PyArg_ParseTuple(arguments, format, &activations, &weights, &masks,
                              &activation_scales, &weight_scales, &zero_points,
                              &minimums, &out, &inputs, &outputs, &groups,
                              &width, &activation_bits, &rows, &out_float);
  } else {
    const char *format = PackedWeight ? "OOOOOOOnnnni|ni:project_w4_row"
                                      : "OOOOOOOnnnni|ni:project_w8_row";
    parsed = PyArg_ParseTuple(arguments, format, &activations, &weights,
                              &activation_scales, &weight_scales, &zero_points,
                              &minimums, &out, &inputs, &outputs, &groups,
                              &width, &activation_bits, &rows, &out_float);
  }
  if (!parsed) {
    return nullptr;
  }
  if (rows < 1 || rows > MaxRows || inputs < 1 || outputs < 1 || width < 1 ||
      width > inputs || width > 131072 || groups != 1 + (inputs - 1) / width ||
      (Sparse && groups > 1 && width % 4) ||
      (activation_bits != 4 && activation_bits != 8) ||
      (out_float != 0 && out_float != 1)) {
    PyErr_SetString(PyExc_ValueError, "Packed row geometry is invalid");
    return nullptr;
  }
  if (minimums != Py_None && zero_points == Py_None) {
    PyErr_SetString(PyExc_ValueError,
                    "Activation minimums require zero points");
    return nullptr;
  }

  const auto packed_width = (width + 1) / 2;
  const auto mask_quartets = (width + 3) / 4;
  const auto mask_width = (mask_quartets + 1) / 2;
  const auto dense_width = PackedWeight ? packed_width : width;
  const auto weight_width =
      Sparse ? mask_quartets * (PackedWeight ? 1 : 2) : dense_width;
  const bool packed_activation = activation_bits == 4;
  const auto activation_width = packed_activation ? packed_width : width;
  Buffer activation_codes, weight_codes, activation_steps, weight_steps;
  Buffer shifts, offsets, mask_codes, result;
  if (!activation_codes.acquire<std::uint8_t>(
          activations, "Activation codes", packed_activation ? 'B' : 'b',
          {rows, groups, activation_width}) ||
      !weight_codes.acquire<std::uint8_t>(weights, "Weight codes", 'B',
                                          {outputs, groups, weight_width}) ||
      (Sparse &&
       !mask_codes.acquire<std::uint8_t>(masks, "Sparse masks", 'B',
                                         {outputs, groups, mask_width})) ||
      !activation_steps.acquire<float>(activation_scales, "Activation scales",
                                       'f', {rows, groups}) ||
      !weight_steps.acquire<float>(weight_scales, "Weight scales", 'f',
                                   {outputs, groups}) ||
      (zero_points != Py_None &&
       !shifts.acquire<std::int32_t>(zero_points, "Zero points", 'i',
                                     {rows, groups})) ||
      (minimums != Py_None &&
       !offsets.acquire<float>(minimums, "Activation minimums", 'f',
                               {rows, groups}))) {
    return nullptr;
  }
  const bool result_ready =
      out_float ? result.acquire<float>(out, "Result", 'f', {rows, outputs},
                                        true)
                : result.acquire<double>(out, "Result", 'd', {rows, outputs},
                                         true);
  if (!result_ready) {
    return nullptr;
  }
  for (const Buffer *source :
       {&activation_codes, &weight_codes, &activation_steps, &weight_steps,
        &shifts, &offsets, &mask_codes}) {
    if (result.overlaps(*source)) {
      PyErr_SetString(PyExc_ValueError, "The result buffer overlaps an input");
      return nullptr;
    }
  }

  const slatequant::cpu::RowProjection row{
      activation_codes.data<const std::uint8_t>(),
      weight_codes.data<const std::uint8_t>(),
      activation_steps.data<const float>(),
      weight_steps.data<const float>(),
      shifts.data<const std::int32_t>(),
      offsets.data<const float>(),
      out_float ? nullptr : result.data<double>(),
      std::size_t(inputs),
      std::size_t(outputs),
      std::size_t(groups),
      int(width),
      out_float ? result.data<float>() : nullptr,
  };
  const auto *mask_data = mask_codes.data<const std::uint8_t>();
  if constexpr (Sparse) {
    if (!slatequant::cpu::valid_sparse_masks(
            mask_data, std::size_t(outputs) * std::size_t(groups),
            int(mask_quartets))) {
      PyErr_SetString(PyExc_ValueError,
                      "Sparse masks require two retained lanes per quartet and "
                      "zero padding");
      return nullptr;
    }
  }
  const bool can_pair = ArmDotProd && width >= (Sparse ? 32 : 16) && rows >= 2;
  const bool can_quad =
      can_pair && rows >= 4 &&
      (Sparse ? width >= 128
              : width >= 256 && width % 32 == 0 && outputs >= 64);
  for (Py_ssize_t index = 0; index < rows;) {
    auto selected = row;
    const auto group_index = index * groups;
    selected.activations += group_index * activation_width;
    selected.activation_scales += group_index;
    if (selected.zero_points != nullptr) {
      selected.zero_points += group_index;
    }
    if (selected.minimums != nullptr) {
      selected.minimums += group_index;
    }
    if (selected.result != nullptr) {
      selected.result += index * outputs;
    }
    if (selected.result32 != nullptr) {
      selected.result32 += index * outputs;
    }
    const bool pair = can_pair && rows - index >= 2;
    const bool quad = can_quad && rows - index >= 4;
    if constexpr (Sparse) {
      if (quad) {
        slatequant::cpu::project_sparse_row<PackedWeight, 4>(
            selected, mask_data, activation_bits);
      } else if (pair) {
        slatequant::cpu::project_sparse_row<PackedWeight, 2>(
            selected, mask_data, activation_bits);
      } else {
        slatequant::cpu::project_sparse_row<PackedWeight>(selected, mask_data,
                                                          activation_bits);
      }
    } else if (quad) {
      slatequant::cpu::project_dense_row<PackedWeight, 4>(selected,
                                                          activation_bits);
    } else if (pair) {
      slatequant::cpu::project_dense_row<PackedWeight, 2>(selected,
                                                          activation_bits);
    } else {
      slatequant::cpu::project_dense_row<PackedWeight>(selected,
                                                       activation_bits);
    }
    index += quad ? 4 : (pair ? 2 : 1);
  }
  Py_RETURN_NONE;
}

inline void project_raw_row_batches(const slatequant::cpu::RowProjection &row,
                                    Py_ssize_t rows, Py_ssize_t groups,
                                    Py_ssize_t width, Py_ssize_t outputs,
                                    int bits, int activation_bits) {
  const auto activation_width =
      activation_bits == 4 ? (width + 1) / 2 : width;
  const bool can_pair = ArmDotProd && width >= 16 && rows >= 2;
  const bool can_quad =
      can_pair && rows >= 4 && width >= 256 && width % 32 == 0 && outputs >= 64;
  for (Py_ssize_t index = 0; index < rows;) {
    auto selected = row;
    const auto group_index = index * groups;
    selected.activations += group_index * activation_width;
    selected.activation_scales += group_index;
    if (selected.zero_points != nullptr) {
      selected.zero_points += group_index;
    }
    if (selected.minimums != nullptr) {
      selected.minimums += group_index;
    }
    if (selected.result != nullptr) {
      selected.result += index * outputs;
    }
    if (selected.result32 != nullptr) {
      selected.result32 += index * outputs;
    }
    const bool pair = can_pair && rows - index >= 2;
    const bool quad = can_quad && rows - index >= 4;
    if (bits == 4) {
      if (quad) {
        slatequant::cpu::project_dense_row<true, 4>(selected, activation_bits);
      } else if (pair) {
        slatequant::cpu::project_dense_row<true, 2>(selected, activation_bits);
      } else {
        slatequant::cpu::project_dense_row<true>(selected, activation_bits);
      }
    } else if (quad) {
      slatequant::cpu::project_dense_row<false, 4>(selected, activation_bits);
    } else if (pair) {
      slatequant::cpu::project_dense_row<false, 2>(selected, activation_bits);
    } else {
      slatequant::cpu::project_dense_row<false>(selected, activation_bits);
    }
    index += quad ? 4 : (pair ? 2 : 1);
  }
}

inline void project_raw_sparse_row_batches(
    const slatequant::cpu::RowProjection &row,
    const std::uint8_t *masks, Py_ssize_t rows, Py_ssize_t groups,
    Py_ssize_t width, Py_ssize_t outputs, int bits) {
  const auto activation_width = width;
  const bool can_pair = ArmDotProd && width >= 32 && rows >= 2;
  const bool can_quad = can_pair && rows >= 4 && width >= 128;
  for (Py_ssize_t index = 0; index < rows;) {
    auto selected = row;
    const auto group_index = index * groups;
    selected.activations += group_index * activation_width;
    selected.activation_scales += group_index;
    if (selected.zero_points != nullptr) {
      selected.zero_points += group_index;
    }
    if (selected.minimums != nullptr) {
      selected.minimums += group_index;
    }
    if (selected.result != nullptr) {
      selected.result += index * outputs;
    }
    if (selected.result32 != nullptr) {
      selected.result32 += index * outputs;
    }
    const bool pair = can_pair && rows - index >= 2;
    const bool quad = can_quad && rows - index >= 4;
    if (bits == 4) {
      if (quad) {
        slatequant::cpu::project_sparse_row<true, 4>(selected, masks, 8);
      } else if (pair) {
        slatequant::cpu::project_sparse_row<true, 2>(selected, masks, 8);
      } else {
        slatequant::cpu::project_sparse_row<true>(selected, masks, 8);
      }
    } else if (quad) {
      slatequant::cpu::project_sparse_row<false, 4>(selected, masks, 8);
    } else if (pair) {
      slatequant::cpu::project_sparse_row<false, 2>(selected, masks, 8);
    } else {
      slatequant::cpu::project_sparse_row<false>(selected, masks, 8);
    }
    index += quad ? 4 : (pair ? 2 : 1);
  }
}

template <bool Affine, int ActivationBits>
PyObject *project_raw_sparse_activation_row(PyObject *, PyObject *arguments) {
  PyObject *activations, *weights, *masks, *weight_scales, *out;
  PyObject *included = Py_None;
  Py_ssize_t inputs, outputs, groups, width, rows;
  int bits;
  int out_float = 0;
  if (!PyArg_ParseTuple(
          arguments, "OOOOOnnnnin|iO:project_raw_sparse_activation_row",
          &activations, &weights, &masks, &weight_scales, &out, &inputs,
          &outputs, &groups, &width, &bits, &rows, &out_float, &included)) {
    return nullptr;
  }
  if (rows < 1 || rows > MaxRows || inputs < 1 || outputs < 1 || width < 1 ||
      width > inputs || width > 131072 ||
      groups != 1 + (inputs - 1) / width || (groups > 1 && width % 4) ||
      (bits != 4 && bits != 8) ||
      (out_float != 0 && out_float != 1)) {
    PyErr_SetString(PyExc_ValueError, "Packed row geometry is invalid");
    return nullptr;
  }
  const auto mask_quartets = (width + 3) / 4;
  const auto mask_width = (mask_quartets + 1) / 2;
  const auto weight_width = mask_quartets * (bits == 4 ? 1 : 2);
  Buffer source, weight_codes, mask_codes, weight_steps, inclusion, result;
  if (!source.acquire<float>(activations, "Activations", 'f',
                             {rows, inputs}) ||
      !weight_codes.acquire<std::uint8_t>(
          weights, "Weight codes", 'B', {outputs, groups, weight_width}) ||
      !mask_codes.acquire<std::uint8_t>(
          masks, "Sparse masks", 'B', {outputs, groups, mask_width}) ||
      !weight_steps.acquire<float>(weight_scales, "Weight scales", 'f',
                                   {outputs, groups}) ||
      (included != Py_None &&
       !inclusion.acquire<std::uint8_t>(included, "Activation mask", '?',
                                        {inputs}))) {
    return nullptr;
  }
  const bool result_ready =
      out_float ? result.acquire<float>(out, "Result", 'f', {rows, outputs},
                                        true)
                : result.acquire<double>(out, "Result", 'd', {rows, outputs},
                                         true);
  if (!result_ready) {
    return nullptr;
  }
  if (result.overlaps(source) || result.overlaps(weight_codes) ||
      result.overlaps(mask_codes) || result.overlaps(weight_steps) ||
      result.overlaps(inclusion)) {
    PyErr_SetString(PyExc_ValueError, "The result buffer overlaps an input");
    return nullptr;
  }
  if (!slatequant::cpu::valid_sparse_masks(
          mask_codes.data<const std::uint8_t>(),
          std::size_t(outputs) * std::size_t(groups), int(mask_quartets))) {
    PyErr_SetString(PyExc_ValueError,
                    "Sparse masks require two retained lanes per quartet and "
                    "zero padding");
    return nullptr;
  }
  if (!slatequant::cpu::finite_activations(
          source.data<const float>(),
          std::size_t(rows) * std::size_t(inputs))) {
    PyErr_SetString(PyExc_ValueError, "Activations must be finite in float32");
    return nullptr;
  }
  slatequant::cpu::ZeroedColumns residuals;
  if (included != Py_None &&
      !raw_residual_columns(inclusion, inputs, width, residuals)) {
    return nullptr;
  }

  auto &scratch = scratch_buffers();
  try {
    const auto group_count = std::size_t(rows) * std::size_t(groups);
    scratch.codes.ensure(group_count * std::size_t(width));
    scratch.steps.ensure(group_count);
    if constexpr (Affine) {
      scratch.zero_points.ensure(group_count);
    }
  } catch (...) {
    PyErr_NoMemory();
    return nullptr;
  }
  auto *codes = scratch.codes.data();
  auto *steps = scratch.steps.data();
  auto *zero_points = Affine ? scratch.zero_points.data() : nullptr;
  const slatequant::cpu::ActivationQuantization grouping{
      source.data<const float>(),
      codes,
      steps,
      zero_points,
      std::size_t(rows),
      std::size_t(inputs),
      std::size_t(groups),
      int(width),
  };
  quantize_raw_groups<Affine, false, ActivationBits>(
      grouping, residuals.count ? &residuals : nullptr);
  const slatequant::cpu::RowProjection row{
      codes,
      weight_codes.data<const std::uint8_t>(),
      steps,
      weight_steps.data<const float>(),
      zero_points,
      nullptr,
      out_float ? nullptr : result.data<double>(),
      std::size_t(inputs),
      std::size_t(outputs),
      std::size_t(groups),
      int(width),
      out_float ? result.data<float>() : nullptr,
  };
  project_raw_sparse_row_batches(row, mask_codes.data<const std::uint8_t>(),
                                 rows, groups, width, outputs, bits);
  Py_RETURN_NONE;
}

template <bool Affine, int ActivationBits>
PyObject *project_raw_activation_row(PyObject *, PyObject *arguments) {
  PyObject *activations, *weights, *weight_scales, *out;
  PyObject *included = Py_None;
  Py_ssize_t inputs, outputs, groups, width, rows;
  int bits;
  int out_float = 0;
  if (!PyArg_ParseTuple(
          arguments, "OOOOnnnnin|iO:project_raw_activation_row",
          &activations, &weights, &weight_scales, &out, &inputs, &outputs,
          &groups, &width, &bits, &rows, &out_float, &included)) {
    return nullptr;
  }
  if (rows < 1 || rows > MaxRows || inputs < 1 || outputs < 1 || width < 1 ||
      width > inputs || width > 131072 ||
      groups != 1 + (inputs - 1) / width || (bits != 4 && bits != 8) ||
      (out_float != 0 && out_float != 1)) {
    PyErr_SetString(PyExc_ValueError, "Packed row geometry is invalid");
    return nullptr;
  }
  const auto packed_width = (width + 1) / 2;
  const auto weight_width = bits == 4 ? packed_width : width;
  Buffer source, weight_codes, weight_steps, inclusion, result;
  if (!source.acquire<float>(activations, "Activations", 'f',
                             {rows, inputs}) ||
      !weight_codes.acquire<std::uint8_t>(
          weights, "Weight codes", 'B', {outputs, groups, weight_width}) ||
      !weight_steps.acquire<float>(weight_scales, "Weight scales", 'f',
                                   {outputs, groups}) ||
      (included != Py_None &&
       !inclusion.acquire<std::uint8_t>(included, "Activation mask", '?',
                                        {inputs}))) {
    return nullptr;
  }
  const bool result_ready =
      out_float ? result.acquire<float>(out, "Result", 'f', {rows, outputs},
                                        true)
                : result.acquire<double>(out, "Result", 'd', {rows, outputs},
                                         true);
  if (!result_ready) {
    return nullptr;
  }
  if (result.overlaps(source) || result.overlaps(weight_codes) ||
      result.overlaps(weight_steps) || result.overlaps(inclusion)) {
    PyErr_SetString(PyExc_ValueError, "The result buffer overlaps an input");
    return nullptr;
  }
  if (!slatequant::cpu::finite_activations(
          source.data<const float>(),
          std::size_t(rows) * std::size_t(inputs))) {
    PyErr_SetString(PyExc_ValueError, "Activations must be finite in float32");
    return nullptr;
  }
  slatequant::cpu::ZeroedColumns residuals;
  if (included != Py_None &&
      !raw_residual_columns(inclusion, inputs, width, residuals)) {
    return nullptr;
  }

  constexpr bool packed_activation = ActivationBits == 4;
  const auto activation_width =
      packed_activation ? (width + 1) / 2 : width;
  auto &scratch = scratch_buffers();
  try {
    const auto group_count = std::size_t(rows) * std::size_t(groups);
    scratch.codes.ensure(group_count * std::size_t(activation_width));
    scratch.steps.ensure(group_count);
    if constexpr (Affine) {
      scratch.zero_points.ensure(group_count);
    }
  } catch (...) {
    PyErr_NoMemory();
    return nullptr;
  }
  auto *codes = scratch.codes.data();
  auto *steps = scratch.steps.data();
  auto *zero_points = Affine ? scratch.zero_points.data() : nullptr;
  const slatequant::cpu::ActivationQuantization grouping{
      source.data<const float>(),
      codes,
      steps,
      zero_points,
      std::size_t(rows),
      std::size_t(inputs),
      std::size_t(groups),
      int(width),
  };
  quantize_raw_groups<Affine, packed_activation, ActivationBits>(
      grouping, residuals.count ? &residuals : nullptr);
  const slatequant::cpu::RowProjection row{
      codes,
      weight_codes.data<const std::uint8_t>(),
      steps,
      weight_steps.data<const float>(),
      zero_points,
      nullptr,
      out_float ? nullptr : result.data<double>(),
      std::size_t(inputs),
      std::size_t(outputs),
      std::size_t(groups),
      int(width),
      out_float ? result.data<float>() : nullptr,
  };
  project_raw_row_batches(row, rows, groups, width, outputs, bits, ActivationBits);
  Py_RETURN_NONE;
}

template <bool Affine, int ActivationBits>
PyObject *project_raw_activation_bank(PyObject *, PyObject *arguments) {
  PyObject *activations, *weights_source, *scales_source, *results_source,
      *outputs_source;
  PyObject *included = Py_None;
  Py_ssize_t inputs, groups, width, rows;
  int bits;
  int out_float = 0;
  if (!PyArg_ParseTuple(
          arguments, "OOOOOnnnni|iO:project_raw_activation_bank",
          &activations, &weights_source, &scales_source, &results_source,
          &outputs_source, &inputs, &groups, &width, &rows, &bits,
          &out_float, &included)) {
    return nullptr;
  }
  if (rows < 1 || rows > MaxRows || inputs < 1 || groups < 1 || width < 1 ||
      width > inputs || width > 131072 ||
      groups != 1 + (inputs - 1) / width || (bits != 4 && bits != 8) ||
      (out_float != 0 && out_float != 1)) {
    PyErr_SetString(PyExc_ValueError, "Packed row geometry is invalid");
    return nullptr;
  }
  SequenceRef weights, scales, results, outputs;
  if (!weights.acquire(weights_source, "Weights must be a sequence") ||
      !scales.acquire(scales_source, "Weight scales must be a sequence") ||
      !results.acquire(results_source, "Results must be a sequence") ||
      !outputs.acquire(outputs_source, "Outputs must be a sequence")) {
    return nullptr;
  }
  const Py_ssize_t count = weights.size();
  if (count < 1 || scales.size() != count || results.size() != count ||
      outputs.size() != count) {
    PyErr_SetString(PyExc_ValueError,
                    "Projection bank sequences must have equal positive lengths");
    return nullptr;
  }
  const auto packed_width = (width + 1) / 2;
  const auto weight_width = bits == 4 ? packed_width : width;
  Buffer source, inclusion;
  if (!source.acquire<float>(activations, "Activations", 'f',
                             {rows, inputs}) ||
      (included != Py_None &&
       !inclusion.acquire<std::uint8_t>(included, "Activation mask", '?',
                                        {inputs}))) {
    return nullptr;
  }
  std::vector<std::unique_ptr<Buffer>> weight_buffers, scale_buffers,
      result_buffers;
  std::vector<Py_ssize_t> layer_outputs;
  try {
    weight_buffers.reserve(std::size_t(count));
    scale_buffers.reserve(std::size_t(count));
    result_buffers.reserve(std::size_t(count));
    layer_outputs.reserve(std::size_t(count));
    for (Py_ssize_t index = 0; index < count; ++index) {
      PyObject *output_object = outputs.item(index);
      if (!PyLong_Check(output_object)) {
        PyErr_SetString(PyExc_TypeError, "Projection outputs must be integers");
        return nullptr;
      }
      const Py_ssize_t outputs_count = PyLong_AsSsize_t(output_object);
      if (outputs_count == -1 && PyErr_Occurred()) {
        return nullptr;
      }
      if (outputs_count < 1) {
        PyErr_SetString(PyExc_ValueError,
                        "Projection outputs must be positive");
        return nullptr;
      }
      auto weight = std::make_unique<Buffer>();
      auto layer_scales = std::make_unique<Buffer>();
      auto result = std::make_unique<Buffer>();
      if (!weight->acquire<std::uint8_t>(
              weights.item(index), "Weight codes", 'B',
              {outputs_count, groups, weight_width}) ||
          !layer_scales->acquire<float>(scales.item(index), "Weight scales",
                                        'f', {outputs_count, groups})) {
        return nullptr;
      }
      const bool result_ready =
          out_float
              ? result->acquire<float>(results.item(index), "Result", 'f',
                                       {rows, outputs_count}, true)
              : result->acquire<double>(results.item(index), "Result", 'd',
                                        {rows, outputs_count}, true);
      if (!result_ready) {
        return nullptr;
      }
      layer_outputs.push_back(outputs_count);
      weight_buffers.push_back(std::move(weight));
      scale_buffers.push_back(std::move(layer_scales));
      result_buffers.push_back(std::move(result));
    }
  } catch (...) {
    PyErr_NoMemory();
    return nullptr;
  }
  for (Py_ssize_t index = 0; index < count; ++index) {
    const Buffer *result = result_buffers[index].get();
    if (result->overlaps(source) || result->overlaps(inclusion)) {
      PyErr_SetString(PyExc_ValueError, "The result buffer overlaps an input");
      return nullptr;
    }
    for (Py_ssize_t other = 0; other < count; ++other) {
      if (result->overlaps(*weight_buffers[other]) ||
          result->overlaps(*scale_buffers[other]) ||
          (other != index && result->overlaps(*result_buffers[other]))) {
        PyErr_SetString(PyExc_ValueError, "The result buffer overlaps an input");
        return nullptr;
      }
    }
  }
  if (!slatequant::cpu::finite_activations(
          source.data<const float>(),
          std::size_t(rows) * std::size_t(inputs))) {
    PyErr_SetString(PyExc_ValueError, "Activations must be finite in float32");
    return nullptr;
  }
  slatequant::cpu::ZeroedColumns residuals;
  if (included != Py_None &&
      !raw_residual_columns(inclusion, inputs, width, residuals)) {
    return nullptr;
  }

  constexpr bool packed_activation = ActivationBits == 4;
  const auto activation_width =
      packed_activation ? (width + 1) / 2 : width;
  auto &scratch = scratch_buffers();
  try {
    const auto group_count = std::size_t(rows) * std::size_t(groups);
    scratch.codes.ensure(group_count * std::size_t(activation_width));
    scratch.steps.ensure(group_count);
    if constexpr (Affine) {
      scratch.zero_points.ensure(group_count);
    }
  } catch (...) {
    PyErr_NoMemory();
    return nullptr;
  }
  auto *codes = scratch.codes.data();
  auto *steps = scratch.steps.data();
  auto *zero_points = Affine ? scratch.zero_points.data() : nullptr;
  const slatequant::cpu::ActivationQuantization grouping{
      source.data<const float>(),
      codes,
      steps,
      zero_points,
      std::size_t(rows),
      std::size_t(inputs),
      std::size_t(groups),
      int(width),
  };
  quantize_raw_groups<Affine, packed_activation, ActivationBits>(
      grouping, residuals.count ? &residuals : nullptr);
  for (Py_ssize_t index = 0; index < count; ++index) {
    const auto outputs_count = layer_outputs[std::size_t(index)];
    const slatequant::cpu::RowProjection row{
        codes,
        weight_buffers[std::size_t(index)]->data<const std::uint8_t>(),
        steps,
        scale_buffers[std::size_t(index)]->data<const float>(),
        zero_points,
        nullptr,
        out_float ? nullptr
                  : result_buffers[std::size_t(index)]->data<double>(),
        std::size_t(inputs),
        std::size_t(outputs_count),
        std::size_t(groups),
        int(width),
        out_float ? result_buffers[std::size_t(index)]->data<float>()
                  : nullptr,
    };
    project_raw_row_batches(
        row, rows, groups, width, outputs_count, bits, ActivationBits);
  }
  Py_RETURN_NONE;
}

template <bool Affine, int ActivationBits>
PyObject *project_raw_sparse_activation_bank(PyObject *, PyObject *arguments) {
  PyObject *activations, *weights_source, *masks_source, *scales_source,
      *results_source, *outputs_source;
  PyObject *included = Py_None;
  Py_ssize_t inputs, groups, width, rows;
  int bits;
  int out_float = 0;
  if (!PyArg_ParseTuple(
          arguments, "OOOOOOnnnni|iO:project_raw_sparse_activation_bank",
          &activations, &weights_source, &masks_source, &scales_source,
          &results_source, &outputs_source, &inputs, &groups, &width, &rows,
          &bits, &out_float, &included)) {
    return nullptr;
  }
  if (rows < 1 || rows > MaxRows || inputs < 1 || groups < 1 || width < 1 ||
      width > inputs || width > 131072 ||
      groups != 1 + (inputs - 1) / width || (groups > 1 && width % 4) ||
      (bits != 4 && bits != 8) ||
      (out_float != 0 && out_float != 1)) {
    PyErr_SetString(PyExc_ValueError, "Packed row geometry is invalid");
    return nullptr;
  }
  SequenceRef weights, masks, scales, results, outputs;
  if (!weights.acquire(weights_source, "Weights must be a sequence") ||
      !masks.acquire(masks_source, "Sparse masks must be a sequence") ||
      !scales.acquire(scales_source, "Weight scales must be a sequence") ||
      !results.acquire(results_source, "Results must be a sequence") ||
      !outputs.acquire(outputs_source, "Outputs must be a sequence")) {
    return nullptr;
  }
  const Py_ssize_t count = weights.size();
  if (count < 1 || masks.size() != count || scales.size() != count ||
      results.size() != count || outputs.size() != count) {
    PyErr_SetString(PyExc_ValueError,
                    "Projection bank sequences must have equal positive lengths");
    return nullptr;
  }
  const auto mask_quartets = (width + 3) / 4;
  const auto mask_width = (mask_quartets + 1) / 2;
  const auto sparse_weight_width = mask_quartets * (bits == 4 ? 1 : 2);
  const auto dense_weight_width = bits == 4 ? (width + 1) / 2 : width;
  Buffer source, inclusion;
  if (!source.acquire<float>(activations, "Activations", 'f',
                             {rows, inputs}) ||
      (included != Py_None &&
       !inclusion.acquire<std::uint8_t>(included, "Activation mask", '?',
                                        {inputs}))) {
    return nullptr;
  }
  std::vector<std::unique_ptr<Buffer>> weight_buffers, mask_buffers,
      scale_buffers, result_buffers;
  std::vector<Py_ssize_t> layer_outputs;
  try {
    weight_buffers.reserve(std::size_t(count));
    mask_buffers.reserve(std::size_t(count));
    scale_buffers.reserve(std::size_t(count));
    result_buffers.reserve(std::size_t(count));
    layer_outputs.reserve(std::size_t(count));
    for (Py_ssize_t index = 0; index < count; ++index) {
      PyObject *output_object = outputs.item(index);
      if (!PyLong_Check(output_object)) {
        PyErr_SetString(PyExc_TypeError, "Projection outputs must be integers");
        return nullptr;
      }
      const Py_ssize_t outputs_count = PyLong_AsSsize_t(output_object);
      if (outputs_count == -1 && PyErr_Occurred()) {
        return nullptr;
      }
      if (outputs_count < 1) {
        PyErr_SetString(PyExc_ValueError,
                        "Projection outputs must be positive");
        return nullptr;
      }
      auto weight = std::make_unique<Buffer>();
      const bool sparse_layer = masks.item(index) != Py_None;
      auto mask = sparse_layer ? std::make_unique<Buffer>() : nullptr;
      auto layer_scales = std::make_unique<Buffer>();
      auto result = std::make_unique<Buffer>();
      const auto layer_weight_width =
          sparse_layer ? sparse_weight_width : dense_weight_width;
      if (!weight->acquire<std::uint8_t>(
              weights.item(index), "Weight codes", 'B',
              {outputs_count, groups, layer_weight_width}) ||
          (sparse_layer &&
           !mask->acquire<std::uint8_t>(
               masks.item(index), "Sparse masks", 'B',
               {outputs_count, groups, mask_width})) ||
          !layer_scales->acquire<float>(scales.item(index), "Weight scales",
                                        'f', {outputs_count, groups})) {
        return nullptr;
      }
      if (sparse_layer && !slatequant::cpu::valid_sparse_masks(
                              mask->data<const std::uint8_t>(),
                              std::size_t(outputs_count) * std::size_t(groups),
                              int(mask_quartets))) {
        PyErr_SetString(PyExc_ValueError,
                        "Sparse masks require two retained lanes per quartet "
                        "and zero padding");
        return nullptr;
      }
      const bool result_ready =
          out_float
              ? result->acquire<float>(results.item(index), "Result", 'f',
                                       {rows, outputs_count}, true)
              : result->acquire<double>(results.item(index), "Result", 'd',
                                        {rows, outputs_count}, true);
      if (!result_ready) {
        return nullptr;
      }
      layer_outputs.push_back(outputs_count);
      weight_buffers.push_back(std::move(weight));
      mask_buffers.push_back(std::move(mask));
      scale_buffers.push_back(std::move(layer_scales));
      result_buffers.push_back(std::move(result));
    }
  } catch (...) {
    PyErr_NoMemory();
    return nullptr;
  }
  for (Py_ssize_t index = 0; index < count; ++index) {
    const Buffer *result = result_buffers[index].get();
    if (result->overlaps(source) || result->overlaps(inclusion)) {
      PyErr_SetString(PyExc_ValueError, "The result buffer overlaps an input");
      return nullptr;
    }
    for (Py_ssize_t other = 0; other < count; ++other) {
      if (result->overlaps(*weight_buffers[other]) ||
          (mask_buffers[other] != nullptr &&
           result->overlaps(*mask_buffers[other])) ||
          result->overlaps(*scale_buffers[other]) ||
          (other != index && result->overlaps(*result_buffers[other]))) {
        PyErr_SetString(PyExc_ValueError, "The result buffer overlaps an input");
        return nullptr;
      }
    }
  }
  if (!slatequant::cpu::finite_activations(
          source.data<const float>(),
          std::size_t(rows) * std::size_t(inputs))) {
    PyErr_SetString(PyExc_ValueError, "Activations must be finite in float32");
    return nullptr;
  }
  slatequant::cpu::ZeroedColumns residuals;
  if (included != Py_None &&
      !raw_residual_columns(inclusion, inputs, width, residuals)) {
    return nullptr;
  }

  auto &scratch = scratch_buffers();
  try {
    const auto group_count = std::size_t(rows) * std::size_t(groups);
    scratch.codes.ensure(group_count * std::size_t(width));
    scratch.steps.ensure(group_count);
    if constexpr (Affine) {
      scratch.zero_points.ensure(group_count);
    }
  } catch (...) {
    PyErr_NoMemory();
    return nullptr;
  }
  auto *codes = scratch.codes.data();
  auto *steps = scratch.steps.data();
  auto *zero_points = Affine ? scratch.zero_points.data() : nullptr;
  const slatequant::cpu::ActivationQuantization grouping{
      source.data<const float>(),
      codes,
      steps,
      zero_points,
      std::size_t(rows),
      std::size_t(inputs),
      std::size_t(groups),
      int(width),
  };
  quantize_raw_groups<Affine, false, ActivationBits>(
      grouping, residuals.count ? &residuals : nullptr);
  for (Py_ssize_t index = 0; index < count; ++index) {
    const auto outputs_count = layer_outputs[std::size_t(index)];
    const slatequant::cpu::RowProjection row{
        codes,
        weight_buffers[std::size_t(index)]->data<const std::uint8_t>(),
        steps,
        scale_buffers[std::size_t(index)]->data<const float>(),
        zero_points,
        nullptr,
        out_float ? nullptr
                  : result_buffers[std::size_t(index)]->data<double>(),
        std::size_t(inputs),
        std::size_t(outputs_count),
        std::size_t(groups),
        int(width),
        out_float ? result_buffers[std::size_t(index)]->data<float>()
                  : nullptr,
    };
    const Buffer *mask = mask_buffers[std::size_t(index)].get();
    if (mask != nullptr) {
      project_raw_sparse_row_batches(
          row, mask->data<const std::uint8_t>(), rows, groups, width,
          outputs_count, bits);
    } else {
      project_raw_row_batches(
          row, rows, groups, width, outputs_count, bits, 8);
    }
  }
  Py_RETURN_NONE;
}

template <bool BFloat, int Bits>
PyObject *project_raw_min_offset_row_typed(
    const Buffer &source, const Buffer &weight_codes,
    const Buffer *mask_codes, const Buffer &weight_steps,
    const Buffer &inclusion, const Buffer &result, Py_ssize_t inputs,
    Py_ssize_t outputs, Py_ssize_t groups, Py_ssize_t width,
    Py_ssize_t rows, int out_float) {
  const bool sparse = mask_codes != nullptr;
  const bool packed_activation = !sparse && Bits == 4;
  const auto activation_width =
      packed_activation ? (width + 1) / 2 : width;
  auto &scratch = scratch_buffers();
  try {
    const auto group_count = std::size_t(rows) * std::size_t(groups);
    scratch.codes.ensure(group_count * std::size_t(activation_width));
    scratch.steps.ensure(group_count);
    scratch.minimums.ensure(group_count);
    scratch.zero_points.ensure(group_count);
  } catch (...) {
    PyErr_NoMemory();
    return nullptr;
  }
  auto *codes = scratch.codes.data();
  auto *steps = scratch.steps.data();
  auto *minimums = scratch.minimums.data();
  auto *zero_points = scratch.zero_points.data();
  const slatequant::cpu::ActivationQuantization grouping{
      source.data<const float>(),
      codes,
      steps,
      zero_points,
      std::size_t(rows),
      std::size_t(inputs),
      std::size_t(groups),
      int(width),
  };
  const auto status = slatequant::cpu::quantize_min_offset_rows<BFloat, Bits>(
      grouping, inclusion.data<const std::uint8_t>(), minimums,
      packed_activation);
  if (status == slatequant::cpu::MinOffsetStatus::Invalid) {
    PyErr_Format(PyExc_ValueError,
                 "Min-offset activations must stay finite in %s",
                 BFloat ? "bfloat16" : "float16");
    return nullptr;
  }
  if (status == slatequant::cpu::MinOffsetStatus::SignedZeroTie) {
    Py_RETURN_FALSE;
  }
  const slatequant::cpu::RowProjection row{
      codes,
      weight_codes.data<const std::uint8_t>(),
      steps,
      weight_steps.data<const float>(),
      zero_points,
      minimums,
      out_float ? nullptr : result.data<double>(),
      std::size_t(inputs),
      std::size_t(outputs),
      std::size_t(groups),
      int(width),
      out_float ? result.data<float>() : nullptr,
  };
  if (sparse) {
    project_raw_sparse_row_batches(row, mask_codes->data<const std::uint8_t>(),
                                   rows, groups, width, outputs, Bits);
  } else {
    project_raw_row_batches(row, rows, groups, width, outputs, Bits,
                            packed_activation ? 4 : 8);
  }
  Py_RETURN_TRUE;
}

PyObject *project_raw_min_offset_row(PyObject *, PyObject *arguments) {
  PyObject *activations, *weights, *masks, *weight_scales, *included, *out;
  Py_ssize_t inputs, outputs, groups, width, rows;
  int bits, bfloat;
  int out_float = 0;
  if (!PyArg_ParseTuple(
          arguments, "OOOOOOnnnniin|i:project_raw_min_offset_row",
          &activations, &weights, &masks, &weight_scales, &included, &out,
          &inputs, &outputs, &groups, &width, &bits, &bfloat, &rows,
          &out_float)) {
    return nullptr;
  }
  if (rows < 1 || rows > MaxRows || inputs < 1 || outputs < 1 || width < 1 ||
      width > inputs || width > 131072 ||
      groups != 1 + (inputs - 1) / width ||
      (masks != Py_None && groups > 1 && width % 4) ||
      (bits != 4 && bits != 8) || (bfloat != 0 && bfloat != 1) ||
      (out_float != 0 && out_float != 1)) {
    PyErr_SetString(PyExc_ValueError, "Packed row geometry is invalid");
    return nullptr;
  }
  if (included == Py_None) {
    PyErr_SetString(PyExc_ValueError,
                    "Minimum-offset projections require an activation mask");
    return nullptr;
  }
  const bool sparse = masks != Py_None;
  const auto mask_quartets = (width + 3) / 4;
  const auto mask_width = (mask_quartets + 1) / 2;
  const auto packed_width = (width + 1) / 2;
  const auto weight_width =
      sparse ? mask_quartets * (bits == 4 ? 1 : 2)
             : (bits == 4 ? packed_width : width);
  Buffer source, weight_codes, mask_codes, weight_steps, inclusion, result;
  if (!source.acquire<float>(activations, "Activations", 'f',
                             {rows, inputs}) ||
      !weight_codes.acquire<std::uint8_t>(
          weights, "Weight codes", 'B', {outputs, groups, weight_width}) ||
      (sparse &&
       !mask_codes.acquire<std::uint8_t>(
           masks, "Sparse masks", 'B', {outputs, groups, mask_width})) ||
      !weight_steps.acquire<float>(weight_scales, "Weight scales", 'f',
                                   {outputs, groups}) ||
      !inclusion.acquire<std::uint8_t>(included, "Activation mask", '?',
                                       {inputs})) {
    return nullptr;
  }
  const bool result_ready =
      out_float ? result.acquire<float>(out, "Result", 'f', {rows, outputs},
                                        true)
                : result.acquire<double>(out, "Result", 'd', {rows, outputs},
                                         true);
  if (!result_ready) {
    return nullptr;
  }
  if (result.overlaps(source) || result.overlaps(weight_codes) ||
      result.overlaps(mask_codes) || result.overlaps(weight_steps) ||
      result.overlaps(inclusion)) {
    PyErr_SetString(PyExc_ValueError, "The result buffer overlaps an input");
    return nullptr;
  }
  if (sparse && !slatequant::cpu::valid_sparse_masks(
                    mask_codes.data<const std::uint8_t>(),
                    std::size_t(outputs) * std::size_t(groups),
                    int(mask_quartets))) {
    PyErr_SetString(PyExc_ValueError,
                    "Sparse masks require two retained lanes per quartet and "
                    "zero padding");
    return nullptr;
  }
  if (!slatequant::cpu::finite_activations(
          source.data<const float>(),
          std::size_t(rows) * std::size_t(inputs))) {
    PyErr_SetString(PyExc_ValueError, "Activations must be finite in float32");
    return nullptr;
  }
  const Buffer *mask_buffer = sparse ? &mask_codes : nullptr;
  if (bfloat) {
    if (bits == 4) {
      return project_raw_min_offset_row_typed<true, 4>(
          source, weight_codes, mask_buffer, weight_steps, inclusion, result,
          inputs, outputs, groups, width, rows, out_float);
    }
    return project_raw_min_offset_row_typed<true, 8>(
        source, weight_codes, mask_buffer, weight_steps, inclusion, result,
        inputs, outputs, groups, width, rows, out_float);
  }
  if (bits == 4) {
    return project_raw_min_offset_row_typed<false, 4>(
        source, weight_codes, mask_buffer, weight_steps, inclusion, result,
        inputs, outputs, groups, width, rows, out_float);
  }
  return project_raw_min_offset_row_typed<false, 8>(
      source, weight_codes, mask_buffer, weight_steps, inclusion, result,
      inputs, outputs, groups, width, rows, out_float);
}

template <bool BFloat, int Bits>
PyObject *project_raw_min_offset_bank_typed(
    const Buffer &source,
    const std::vector<std::unique_ptr<Buffer>> &weight_buffers,
    const std::vector<std::unique_ptr<Buffer>> &mask_buffers,
    const std::vector<std::unique_ptr<Buffer>> &scale_buffers,
    const std::vector<std::unique_ptr<Buffer>> &result_buffers,
    const std::vector<Py_ssize_t> &layer_outputs, const Buffer &inclusion,
    Py_ssize_t inputs, Py_ssize_t groups, Py_ssize_t width, Py_ssize_t rows,
    int out_float, bool packed_activation) {
  const auto activation_width =
      packed_activation ? (width + 1) / 2 : width;
  auto &scratch = scratch_buffers();
  try {
    const auto group_count = std::size_t(rows) * std::size_t(groups);
    scratch.codes.ensure(group_count * std::size_t(activation_width));
    scratch.steps.ensure(group_count);
    scratch.minimums.ensure(group_count);
    scratch.zero_points.ensure(group_count);
  } catch (...) {
    PyErr_NoMemory();
    return nullptr;
  }
  auto *codes = scratch.codes.data();
  auto *steps = scratch.steps.data();
  auto *minimums = scratch.minimums.data();
  auto *zero_points = scratch.zero_points.data();
  const slatequant::cpu::ActivationQuantization grouping{
      source.data<const float>(),
      codes,
      steps,
      zero_points,
      std::size_t(rows),
      std::size_t(inputs),
      std::size_t(groups),
      int(width),
  };
  const auto status = slatequant::cpu::quantize_min_offset_rows<BFloat, Bits>(
      grouping, inclusion.data<const std::uint8_t>(), minimums,
      packed_activation);
  if (status == slatequant::cpu::MinOffsetStatus::Invalid) {
    PyErr_Format(PyExc_ValueError,
                 "Min-offset activations must stay finite in %s",
                 BFloat ? "bfloat16" : "float16");
    return nullptr;
  }
  if (status == slatequant::cpu::MinOffsetStatus::SignedZeroTie) {
    Py_RETURN_FALSE;
  }
  for (std::size_t index = 0; index < weight_buffers.size(); ++index) {
    const auto outputs_count = layer_outputs[index];
    const slatequant::cpu::RowProjection row{
        codes,
        weight_buffers[index]->data<const std::uint8_t>(),
        steps,
        scale_buffers[index]->data<const float>(),
        zero_points,
        minimums,
        out_float ? nullptr : result_buffers[index]->data<double>(),
        std::size_t(inputs),
        std::size_t(outputs_count),
        std::size_t(groups),
        int(width),
        out_float ? result_buffers[index]->data<float>() : nullptr,
    };
    const Buffer *mask = mask_buffers[index].get();
    if (mask != nullptr) {
      project_raw_sparse_row_batches(
          row, mask->data<const std::uint8_t>(), rows, groups, width,
          outputs_count, Bits);
    } else {
      project_raw_row_batches(row, rows, groups, width, outputs_count, Bits,
                              packed_activation ? 4 : 8);
    }
  }
  Py_RETURN_TRUE;
}

PyObject *project_raw_min_offset_bank(PyObject *, PyObject *arguments) {
  PyObject *activations, *weights_source, *masks_source, *scales_source,
      *results_source, *outputs_source, *included;
  Py_ssize_t inputs, groups, width, rows;
  int bits, bfloat;
  int out_float = 0;
  if (!PyArg_ParseTuple(
          arguments, "OOOOOOOnnnnii|i:project_raw_min_offset_bank",
          &activations, &weights_source, &masks_source, &scales_source,
          &results_source, &outputs_source, &included, &inputs, &groups,
          &width, &rows, &bits, &bfloat, &out_float)) {
    return nullptr;
  }
  if (rows < 1 || rows > MaxRows || inputs < 1 || groups < 1 || width < 1 ||
      width > inputs || width > 131072 ||
      groups != 1 + (inputs - 1) / width ||
      (bits != 4 && bits != 8) || (bfloat != 0 && bfloat != 1) ||
      (out_float != 0 && out_float != 1)) {
    PyErr_SetString(PyExc_ValueError, "Packed row geometry is invalid");
    return nullptr;
  }
  if (included == Py_None) {
    PyErr_SetString(PyExc_ValueError,
                    "Minimum-offset projections require an activation mask");
    return nullptr;
  }
  SequenceRef weights, masks, scales, results, outputs;
  if (!weights.acquire(weights_source, "Weights must be a sequence") ||
      !masks.acquire(masks_source, "Sparse masks must be a sequence") ||
      !scales.acquire(scales_source, "Weight scales must be a sequence") ||
      !results.acquire(results_source, "Results must be a sequence") ||
      !outputs.acquire(outputs_source, "Outputs must be a sequence")) {
    return nullptr;
  }
  const Py_ssize_t count = weights.size();
  if (count < 1 || masks.size() != count || scales.size() != count ||
      results.size() != count || outputs.size() != count) {
    PyErr_SetString(PyExc_ValueError,
                    "Projection bank sequences must have equal positive lengths");
    return nullptr;
  }
  bool any_sparse = false;
  for (Py_ssize_t index = 0; index < count; ++index) {
    if (masks.item(index) != Py_None) {
      any_sparse = true;
      break;
    }
  }
  if (any_sparse && groups > 1 && width % 4) {
    PyErr_SetString(PyExc_ValueError, "Packed row geometry is invalid");
    return nullptr;
  }
  const auto mask_quartets = (width + 3) / 4;
  const auto mask_width = (mask_quartets + 1) / 2;
  const auto sparse_weight_width = mask_quartets * (bits == 4 ? 1 : 2);
  const auto dense_weight_width = bits == 4 ? (width + 1) / 2 : width;
  Buffer source, inclusion;
  if (!source.acquire<float>(activations, "Activations", 'f',
                             {rows, inputs}) ||
      !inclusion.acquire<std::uint8_t>(included, "Activation mask", '?',
                                       {inputs})) {
    return nullptr;
  }
  std::vector<std::unique_ptr<Buffer>> weight_buffers, mask_buffers,
      scale_buffers, result_buffers;
  std::vector<Py_ssize_t> layer_outputs;
  bool dense_all = true;
  try {
    weight_buffers.reserve(std::size_t(count));
    mask_buffers.reserve(std::size_t(count));
    scale_buffers.reserve(std::size_t(count));
    result_buffers.reserve(std::size_t(count));
    layer_outputs.reserve(std::size_t(count));
    for (Py_ssize_t index = 0; index < count; ++index) {
      PyObject *output_object = outputs.item(index);
      if (!PyLong_Check(output_object)) {
        PyErr_SetString(PyExc_TypeError, "Projection outputs must be integers");
        return nullptr;
      }
      const Py_ssize_t outputs_count = PyLong_AsSsize_t(output_object);
      if (outputs_count == -1 && PyErr_Occurred()) {
        return nullptr;
      }
      if (outputs_count < 1) {
        PyErr_SetString(PyExc_ValueError,
                        "Projection outputs must be positive");
        return nullptr;
      }
      auto weight = std::make_unique<Buffer>();
      const bool sparse_layer = masks.item(index) != Py_None;
      dense_all = dense_all && !sparse_layer;
      auto mask = sparse_layer ? std::make_unique<Buffer>() : nullptr;
      auto layer_scales = std::make_unique<Buffer>();
      auto result = std::make_unique<Buffer>();
      const auto layer_weight_width =
          sparse_layer ? sparse_weight_width : dense_weight_width;
      if (!weight->acquire<std::uint8_t>(
              weights.item(index), "Weight codes", 'B',
              {outputs_count, groups, layer_weight_width}) ||
          (sparse_layer &&
           !mask->acquire<std::uint8_t>(
               masks.item(index), "Sparse masks", 'B',
               {outputs_count, groups, mask_width})) ||
          !layer_scales->acquire<float>(scales.item(index), "Weight scales",
                                        'f', {outputs_count, groups})) {
        return nullptr;
      }
      if (sparse_layer && !slatequant::cpu::valid_sparse_masks(
                              mask->data<const std::uint8_t>(),
                              std::size_t(outputs_count) * std::size_t(groups),
                              int(mask_quartets))) {
        PyErr_SetString(PyExc_ValueError,
                        "Sparse masks require two retained lanes per quartet "
                        "and zero padding");
        return nullptr;
      }
      const bool result_ready =
          out_float
              ? result->acquire<float>(results.item(index), "Result", 'f',
                                       {rows, outputs_count}, true)
              : result->acquire<double>(results.item(index), "Result", 'd',
                                        {rows, outputs_count}, true);
      if (!result_ready) {
        return nullptr;
      }
      layer_outputs.push_back(outputs_count);
      weight_buffers.push_back(std::move(weight));
      mask_buffers.push_back(std::move(mask));
      scale_buffers.push_back(std::move(layer_scales));
      result_buffers.push_back(std::move(result));
    }
  } catch (...) {
    PyErr_NoMemory();
    return nullptr;
  }
  for (Py_ssize_t index = 0; index < count; ++index) {
    const Buffer *result = result_buffers[index].get();
    if (result->overlaps(source) || result->overlaps(inclusion)) {
      PyErr_SetString(PyExc_ValueError, "The result buffer overlaps an input");
      return nullptr;
    }
    for (Py_ssize_t other = 0; other < count; ++other) {
      if (result->overlaps(*weight_buffers[other]) ||
          (mask_buffers[other] != nullptr &&
           result->overlaps(*mask_buffers[other])) ||
          result->overlaps(*scale_buffers[other]) ||
          (other != index && result->overlaps(*result_buffers[other]))) {
        PyErr_SetString(PyExc_ValueError, "The result buffer overlaps an input");
        return nullptr;
      }
    }
  }
  if (!slatequant::cpu::finite_activations(
          source.data<const float>(),
          std::size_t(rows) * std::size_t(inputs))) {
    PyErr_SetString(PyExc_ValueError, "Activations must be finite in float32");
    return nullptr;
  }
  const bool packed_activation = dense_all && bits == 4;
  if (bfloat) {
    if (bits == 4) {
      return project_raw_min_offset_bank_typed<true, 4>(
          source, weight_buffers, mask_buffers, scale_buffers, result_buffers,
          layer_outputs, inclusion, inputs, groups, width, rows, out_float,
          packed_activation);
    }
    return project_raw_min_offset_bank_typed<true, 8>(
        source, weight_buffers, mask_buffers, scale_buffers, result_buffers,
        layer_outputs, inclusion, inputs, groups, width, rows, out_float,
        packed_activation);
  }
  if (bits == 4) {
    return project_raw_min_offset_bank_typed<false, 4>(
        source, weight_buffers, mask_buffers, scale_buffers, result_buffers,
        layer_outputs, inclusion, inputs, groups, width, rows, out_float,
        packed_activation);
  }
  return project_raw_min_offset_bank_typed<false, 8>(
      source, weight_buffers, mask_buffers, scale_buffers, result_buffers,
      layer_outputs, inclusion, inputs, groups, width, rows, out_float,
      packed_activation);
}

template <bool Affine, bool ZeroResiduals = false>
void quantize_rows(const slatequant::cpu::ActivationQuantization &grouping,
                   int bits, bool packed,
                   const slatequant::cpu::ZeroedColumns *columns = nullptr) {
  if (packed) {
    slatequant::cpu::quantize_rows<Affine, true, 4, ZeroResiduals>(grouping,
                                                                   columns);
  } else if (bits == 4) {
    slatequant::cpu::quantize_rows<Affine, false, 4, ZeroResiduals>(grouping,
                                                                    columns);
  } else {
    slatequant::cpu::quantize_rows<Affine, false, 8, ZeroResiduals>(grouping,
                                                                    columns);
  }
}

bool activation_geometry(Py_ssize_t rows, Py_ssize_t inputs, Py_ssize_t groups,
                         Py_ssize_t width, int bits, int storage_bits) {
  if (rows < 1 || inputs < 1 || width < 1 || width > inputs || width > 131072 ||
      groups != 1 + (inputs - 1) / width || (bits != 4 && bits != 8) ||
      (storage_bits != bits && storage_bits != 8)) {
    PyErr_SetString(PyExc_ValueError, "Activation group geometry is invalid");
    return false;
  }
  return true;
}

bool disjoint_activation_buffers(
    std::initializer_list<const Buffer *> buffers) {
  for (auto left = buffers.begin(); left != buffers.end(); ++left) {
    for (auto right = left + 1; right != buffers.end(); ++right) {
      if ((*left)->overlaps(**right)) {
        PyErr_SetString(PyExc_ValueError, "Activation buffers overlap");
        return false;
      }
    }
  }
  return true;
}

PyObject *quantize_activations(PyObject *, PyObject *arguments) {
  PyObject *values, *codes, *scales, *zero_points;
  PyObject *included = Py_None;
  Py_ssize_t rows, inputs, groups, width;
  int bits, affine;
  int storage_bits = -1;
  if (!PyArg_ParseTuple(arguments, "OOOOnnnnii|iO:quantize_activations",
                        &values, &codes, &scales, &zero_points, &rows, &inputs,
                        &groups, &width, &bits, &affine, &storage_bits,
                        &included)) {
    return nullptr;
  }
  if (storage_bits == -1) {
    storage_bits = bits;
  }
  if (!activation_geometry(rows, inputs, groups, width, bits, storage_bits)) {
    return nullptr;
  }
  if (affine != 0 && affine != 1) {
    PyErr_SetString(PyExc_ValueError, "Activation group geometry is invalid");
    return nullptr;
  }
  if (bool(affine) != (zero_points != Py_None)) {
    PyErr_SetString(PyExc_ValueError,
                    "Affine activation codes require zero points");
    return nullptr;
  }

  const bool packed = storage_bits == 4;
  const auto code_width = packed ? (width + 1) / 2 : width;
  Buffer source, mask, result_codes, result_scales, result_shifts;
  if (!source.acquire<float>(values, "Activation values", 'f',
                             {rows, inputs}) ||
      (included != Py_None &&
       !mask.acquire<std::uint8_t>(included, "Activation mask", '?',
                                   {inputs})) ||
      !result_codes.acquire<std::uint8_t>(codes, "Activation codes",
                                          packed ? 'B' : 'b',
                                          {rows, groups, code_width}, true) ||
      !result_scales.acquire<float>(scales, "Activation scales", 'f',
                                    {rows, groups}, true) ||
      (affine && !result_shifts.acquire<std::int32_t>(
                     zero_points, "Zero points", 'i', {rows, groups}, true))) {
    return nullptr;
  }
  if (!disjoint_activation_buffers(
          {&source, &mask, &result_codes, &result_scales, &result_shifts})) {
    return nullptr;
  }
  if (!slatequant::cpu::finite_activations(
          source.data<const float>(),
          std::size_t(rows) * std::size_t(inputs))) {
    PyErr_SetString(PyExc_ValueError, "Activations must be finite in float32");
    return nullptr;
  }

  slatequant::cpu::ZeroedColumns residuals;
  if (included != Py_None) {
    const auto *keep = mask.data<const std::uint8_t>();
    for (std::size_t column = 0; column < std::size_t(inputs); ++column) {
      if (keep[column]) {
        continue;
      }
      if (residuals.count == residuals.positions.size() ||
          width > slatequant::cpu::MaxZeroedGroupWidth) {
        PyErr_SetString(PyExc_ValueError,
                        "Activation residual geometry is invalid");
        return nullptr;
      }
      residuals.positions[residuals.count++] = column;
    }
  }

  const slatequant::cpu::ActivationQuantization grouping{
      source.data<const float>(),  result_codes.data<std::uint8_t>(),
      result_scales.data<float>(), result_shifts.data<std::int32_t>(),
      std::size_t(rows),           std::size_t(inputs),
      std::size_t(groups),         int(width),
  };
  if (residuals.count && affine) {
    quantize_rows<true, true>(grouping, bits, packed, &residuals);
  } else if (residuals.count) {
    quantize_rows<false, true>(grouping, bits, packed, &residuals);
  } else if (affine) {
    quantize_rows<true>(grouping, bits, packed);
  } else {
    quantize_rows<false>(grouping, bits, packed);
  }
  Py_RETURN_NONE;
}

template <bool BFloat>
slatequant::cpu::MinOffsetStatus quantize_min_offset_rows(
    const slatequant::cpu::ActivationQuantization &grouping,
    const std::uint8_t *included, float *minimums, int bits, bool packed) {
  if (bits == 4) {
    return slatequant::cpu::quantize_min_offset_rows<BFloat, 4>(
        grouping, included, minimums, packed);
  }
  return slatequant::cpu::quantize_min_offset_rows<BFloat, 8>(
      grouping, included, minimums, false);
}

PyObject *quantize_min_offset(PyObject *, PyObject *arguments) {
  PyObject *values, *included, *codes, *scales, *zero_points, *minimums;
  Py_ssize_t rows, inputs, groups, width;
  int bits, bfloat;
  int storage_bits = -1;
  if (!PyArg_ParseTuple(arguments, "OOOOOOnnnnii|i:quantize_min_offset",
                        &values, &included, &codes, &scales, &zero_points,
                        &minimums, &rows, &inputs, &groups, &width, &bits,
                        &bfloat, &storage_bits)) {
    return nullptr;
  }
  if (storage_bits == -1) {
    storage_bits = bits;
  }
  if (!activation_geometry(rows, inputs, groups, width, bits, storage_bits)) {
    return nullptr;
  }
  if (bfloat != 0 && bfloat != 1) {
    PyErr_SetString(PyExc_ValueError, "Activation precision is invalid");
    return nullptr;
  }

  const bool packed = storage_bits == 4;
  const auto code_width = packed ? (width + 1) / 2 : width;
  Buffer source, mask, result_codes, result_scales, result_shifts,
      result_minimums;
  if (!source.acquire<float>(values, "Activation values", 'f',
                             {rows, inputs}) ||
      !mask.acquire<std::uint8_t>(included, "Activation mask", '?', {inputs}) ||
      !result_codes.acquire<std::uint8_t>(codes, "Activation codes",
                                          packed ? 'B' : 'b',
                                          {rows, groups, code_width}, true) ||
      !result_scales.acquire<float>(scales, "Activation scales", 'f',
                                    {rows, groups}, true) ||
      !result_shifts.acquire<std::int32_t>(zero_points, "Zero points", 'i',
                                           {rows, groups}, true) ||
      !result_minimums.acquire<float>(minimums, "Activation minimums", 'f',
                                      {rows, groups}, true)) {
    return nullptr;
  }
  if (!disjoint_activation_buffers({&source, &mask, &result_codes,
                                    &result_scales, &result_shifts,
                                    &result_minimums})) {
    return nullptr;
  }
  if (!slatequant::cpu::finite_activations(
          source.data<const float>(),
          std::size_t(rows) * std::size_t(inputs))) {
    PyErr_SetString(PyExc_ValueError, "Activations must be finite in float32");
    return nullptr;
  }

  const slatequant::cpu::ActivationQuantization grouping{
      source.data<const float>(),  result_codes.data<std::uint8_t>(),
      result_scales.data<float>(), result_shifts.data<std::int32_t>(),
      std::size_t(rows),           std::size_t(inputs),
      std::size_t(groups),         int(width),
  };
  const auto *inclusion = mask.data<const std::uint8_t>();
  auto *offsets = result_minimums.data<float>();
  const auto status = bfloat ? quantize_min_offset_rows<true>(
                                   grouping, inclusion, offsets, bits, packed)
                             : quantize_min_offset_rows<false>(
                                   grouping, inclusion, offsets, bits, packed);
  if (status == slatequant::cpu::MinOffsetStatus::Invalid) {
    PyErr_Format(PyExc_ValueError,
                 "Min-offset activations must stay finite in %s",
                 bfloat ? "bfloat16" : "float16");
    return nullptr;
  }
  return PyBool_FromLong(status == slatequant::cpu::MinOffsetStatus::Success);
}

PyObject *finite_float32(PyObject *, PyObject *arguments) {
  PyObject *values;
  Py_ssize_t count;
  if (!PyArg_ParseTuple(arguments, "On:finite_float32", &values, &count)) {
    return nullptr;
  }
  Buffer source;
  if (!source.acquire<float>(values, "Tensor values", 'f', {count})) {
    return nullptr;
  }
  return PyBool_FromLong(slatequant::cpu::finite_activations(
      source.data<const float>(), std::size_t(count)));
}

PyMethodDef methods[] = {
    {"finite_float32", finite_float32, METH_VARARGS,
     "Check a contiguous CPU float32 buffer for finite values."},
    {"quantize_activations", quantize_activations, METH_VARARGS,
     "Pack finite CPU activation rows with symmetric or affine scaling."},
    {"quantize_min_offset", quantize_min_offset, METH_VARARGS,
     "Quantize CPU activation rows with narrow steps and real minimums."},
    {"project_raw_symmetric_row", project_raw_activation_row<false, 8>,
     METH_VARARGS,
     "Quantize and project symmetric eight-bit CPU activation rows."},
    {"project_raw_affine_row", project_raw_activation_row<true, 8>, METH_VARARGS,
     "Quantize and project affine eight-bit CPU activation rows."},
    {"project_raw_symmetric_row4", project_raw_activation_row<false, 4>,
     METH_VARARGS,
     "Quantize and project symmetric four-bit CPU activation rows."},
    {"project_raw_affine_row4", project_raw_activation_row<true, 4>,
     METH_VARARGS,
     "Quantize and project affine four-bit CPU activation rows."},
    {"project_raw_symmetric_bank", project_raw_activation_bank<false, 8>,
     METH_VARARGS,
     "Quantize once and project symmetric eight-bit rows through dense weights."},
    {"project_raw_affine_bank", project_raw_activation_bank<true, 8>,
     METH_VARARGS,
     "Quantize once and project affine eight-bit rows through dense weights."},
    {"project_raw_symmetric_bank4", project_raw_activation_bank<false, 4>,
     METH_VARARGS,
     "Quantize once and project symmetric four-bit rows through dense weights."},
    {"project_raw_affine_bank4", project_raw_activation_bank<true, 4>,
     METH_VARARGS,
     "Quantize once and project affine four-bit rows through dense weights."},
    {"project_raw_sparse_symmetric_row",
     project_raw_sparse_activation_row<false, 8>, METH_VARARGS,
     "Quantize and project symmetric eight-bit rows through 2:4 weights."},
    {"project_raw_sparse_affine_row",
     project_raw_sparse_activation_row<true, 8>, METH_VARARGS,
     "Quantize and project affine eight-bit rows through 2:4 weights."},
    {"project_raw_sparse_symmetric_row4",
     project_raw_sparse_activation_row<false, 4>, METH_VARARGS,
     "Quantize and project symmetric four-bit rows through 2:4 weights."},
    {"project_raw_sparse_affine_row4",
     project_raw_sparse_activation_row<true, 4>, METH_VARARGS,
     "Quantize and project affine four-bit rows through 2:4 weights."},
    {"project_raw_sparse_symmetric_bank",
     project_raw_sparse_activation_bank<false, 8>, METH_VARARGS,
     "Quantize once and project symmetric eight-bit rows through 2:4 weights."},
    {"project_raw_sparse_affine_bank",
     project_raw_sparse_activation_bank<true, 8>, METH_VARARGS,
     "Quantize once and project affine eight-bit rows through 2:4 weights."},
    {"project_raw_sparse_symmetric_bank4",
     project_raw_sparse_activation_bank<false, 4>, METH_VARARGS,
     "Quantize once and project symmetric four-bit rows through 2:4 weights."},
    {"project_raw_sparse_affine_bank4",
     project_raw_sparse_activation_bank<true, 4>, METH_VARARGS,
     "Quantize once and project affine four-bit rows through 2:4 weights."},
    {"project_raw_min_offset_row", project_raw_min_offset_row, METH_VARARGS,
     "Quantize and project minimum-offset CPU activation rows."},
    {"project_raw_min_offset_bank", project_raw_min_offset_bank, METH_VARARGS,
     "Quantize once and project minimum-offset rows through dense, mixed or "
     "2:4 weights."},
    {"project_w4_row", project_row<true>, METH_VARARGS,
     "Compute CPU activation rows with dense signed four-bit weights."},
    {"project_w8_row", project_row<false>, METH_VARARGS,
     "Compute CPU activation rows with dense signed eight-bit weights."},
    {"project_sparse_w4_row", project_row<true, true>, METH_VARARGS,
     "Compute CPU activation rows with 2:4 signed four-bit weights."},
    {"project_sparse_w8_row", project_row<false, true>, METH_VARARGS,
     "Compute CPU activation rows with 2:4 signed eight-bit weights."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_native_cpu",
    "Native CPU packed projection kernels.",
    0,
    methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__native_cpu() {
  PyObject *native = PyModule_Create(&module);
  if (native != nullptr &&
      (PyModule_AddIntConstant(native, "MAX_ROWS", MaxRows) < 0 ||
       PyModule_AddIntConstant(native, "ARM_DOTPROD", ArmDotProd) < 0 ||
       PyModule_AddIntConstant(native, "A4_BYTE_ACTIVATIONS", 1) < 0 ||
       PyModule_AddIntConstant(native, "RAW_RESIDUAL", 1) < 0 ||
       PyModule_AddIntConstant(native, "RAW_MIN_OFFSET", 1) < 0 ||
       PyModule_AddIntConstant(native, "MAX_ZEROED_COLUMNS",
                               slatequant::cpu::MaxZeroedColumns) < 0 ||
       PyModule_AddIntConstant(native, "MAX_ZEROED_GROUP_WIDTH",
                               slatequant::cpu::MaxZeroedGroupWidth) < 0)) {
    Py_DECREF(native);
    return nullptr;
  }
  return native;
}
