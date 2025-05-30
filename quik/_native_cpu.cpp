#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "_cpu_sparse_row.h"

namespace {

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

template <bool PackedWeight, bool Sparse = false>
PyObject *project_row(PyObject *, PyObject *arguments) {
  PyObject *activations, *weights, *activation_scales, *weight_scales;
  PyObject *zero_points, *minimums, *out;
  PyObject *masks = Py_None;
  Py_ssize_t inputs, outputs, groups, width;
  int activation_bits;
  int parsed;
  if constexpr (Sparse) {
    const char *format = PackedWeight ? "OOOOOOOOnnnni:project_sparse_w4_row"
                                      : "OOOOOOOOnnnni:project_sparse_w8_row";
    parsed = PyArg_ParseTuple(arguments, format, &activations, &weights, &masks,
                              &activation_scales, &weight_scales, &zero_points,
                              &minimums, &out, &inputs, &outputs, &groups,
                              &width, &activation_bits);
  } else {
    const char *format = PackedWeight ? "OOOOOOOnnnni:project_w4_row"
                                      : "OOOOOOOnnnni:project_w8_row";
    parsed = PyArg_ParseTuple(arguments, format, &activations, &weights,
                              &activation_scales, &weight_scales, &zero_points,
                              &minimums, &out, &inputs, &outputs, &groups,
                              &width, &activation_bits);
  }
  if (!parsed) {
    return nullptr;
  }
  if (inputs < 1 || outputs < 1 || width < 1 || width > inputs ||
      width > 131072 || groups != 1 + (inputs - 1) / width ||
      (Sparse && groups > 1 && width % 4) ||
      (activation_bits != 4 && activation_bits != 8)) {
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
  Buffer activation_codes, weight_codes, activation_steps, weight_steps;
  Buffer shifts, offsets, mask_codes, result;
  if (!activation_codes.acquire<std::uint8_t>(
          activations, "Activation codes", packed_activation ? 'B' : 'b',
          {1, groups, packed_activation ? packed_width : width}) ||
      !weight_codes.acquire<std::uint8_t>(weights, "Weight codes", 'B',
                                          {outputs, groups, weight_width}) ||
      (Sparse &&
       !mask_codes.acquire<std::uint8_t>(masks, "Sparse masks", 'B',
                                         {outputs, groups, mask_width})) ||
      !activation_steps.acquire<float>(activation_scales, "Activation scales",
                                       'f', {1, groups}) ||
      !weight_steps.acquire<float>(weight_scales, "Weight scales", 'f',
                                   {outputs, groups}) ||
      (zero_points != Py_None &&
       !shifts.acquire<std::int32_t>(zero_points, "Zero points", 'i',
                                     {1, groups})) ||
      (minimums != Py_None &&
       !offsets.acquire<float>(minimums, "Activation minimums", 'f',
                               {1, groups})) ||
      !result.acquire<double>(out, "Result", 'd', {1, outputs}, true)) {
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

  const quik::cpu::RowProjection row{
      activation_codes.data<const std::uint8_t>(),
      weight_codes.data<const std::uint8_t>(),
      activation_steps.data<const float>(),
      weight_steps.data<const float>(),
      shifts.data<const std::int32_t>(),
      offsets.data<const float>(),
      result.data<double>(),
      std::size_t(inputs),
      std::size_t(outputs),
      std::size_t(groups),
      int(width),
  };
  if constexpr (Sparse) {
    const auto *data = mask_codes.data<const std::uint8_t>();
    if (!quik::cpu::valid_sparse_masks(
            data, std::size_t(outputs) * std::size_t(groups),
            int(mask_quartets))) {
      PyErr_SetString(PyExc_ValueError,
                      "Sparse masks require two retained lanes per quartet and "
                      "zero padding");
      return nullptr;
    }
    quik::cpu::project_sparse_row<PackedWeight>(row, data, activation_bits);
  } else {
    quik::cpu::project_dense_row<PackedWeight>(row, activation_bits);
  }
  Py_RETURN_NONE;
}

PyMethodDef methods[] = {
    {"project_w4_row", project_row<true>, METH_VARARGS,
     "Compute one CPU activation row with dense signed four-bit weights."},
    {"project_w8_row", project_row<false>, METH_VARARGS,
     "Compute one CPU activation row with dense signed eight-bit weights."},
    {"project_sparse_w4_row", project_row<true, true>, METH_VARARGS,
     "Compute one CPU activation row with 2:4 signed four-bit weights."},
    {"project_sparse_w8_row", project_row<false, true>, METH_VARARGS,
     "Compute one CPU activation row with 2:4 signed eight-bit weights."},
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

PyMODINIT_FUNC PyInit__native_cpu() { return PyModule_Create(&module); }
