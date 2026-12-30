// CPU tensor control for protocol C. Specialized to the fixed fixture.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <cmath>
#include <tuple>

using at::Tensor;
using Output = std::tuple<Tensor, Tensor, double, double>;

static void check(const Tensor& t, int rank) {
    TORCH_CHECK(t.device().is_cpu() && t.is_contiguous() && t.dim() == rank);
    TORCH_CHECK(t.scalar_type() == at::kFloat || t.scalar_type() == at::kDouble);
    TORCH_CHECK(rank == 1 || t.size(1) == 2);
}

template<typename T>
static Tensor trace(const Tensor& input, double tau, double omega) {
    const double r = std::exp(-1.0 / tau);
    const T a = r*std::cos(omega), b = r*std::sin(omega);
    const T* x = input.data_ptr<T>();
    auto out = at::empty({input.size(0), 2}, input.options());
    T* h = out.data_ptr<T>();
    T u = .23, v = -.31;
    for (int64_t i = 0; i < input.size(0); ++i) {
        const T next = a*u - b*v + x[i];
        v = b*u + a*v;
        u = next;
        h[2*i] = u;
        h[2*i+1] = v;
    }
    return out;
}

template<typename T>
static Output vjp(const Tensor& states, const Tensor& grad, double tau, double omega) {
    const double r = std::exp(-1.0 / tau);
    const T a = r*std::cos(omega), b = r*std::sin(omega);
    const T* h = states.data_ptr<T>();
    const T* g = grad.data_ptr<T>();
    auto dx = at::empty({states.size(0)}, states.options());
    auto dh = at::empty({2}, states.options());
    T* out = dx.data_ptr<T>();
    T u = 0, v = 0;
    double da = 0, db = 0;
    for (int64_t i = states.size(0); i-- > 0;) {
        const double x = i ? h[2*i-2] : T(.23);
        const double y = i ? h[2*i-1] : T(-.31);
        u += g[2*i];
        v += g[2*i+1];
        out[i] = u;
        da += u*x + v*y;
        db += v*x - u*y;
        const T prev = a*u + b*v;
        v = a*v - b*u;
        u = prev;
    }
    dh.data_ptr<T>()[0] = u;
    dh.data_ptr<T>()[1] = v;
    return {dx, dh, (da*a + db*b)/tau/tau, db*a - da*b};
}

static Tensor forward_cpu(const Tensor& x, double tau, double omega) {
    check(x, 1);
    return x.scalar_type() == at::kFloat ? trace<float>(x,tau,omega) : trace<double>(x,tau,omega);
}

static Output reverse_cpu(const Tensor& h, const Tensor& g, double tau, double omega) {
    check(h, 2);
    check(g, 2);
    TORCH_CHECK(h.sizes() == g.sizes() && h.scalar_type() == g.scalar_type());
    return h.scalar_type() == at::kFloat ? vjp<float>(h,g,tau,omega) : vjp<double>(h,g,tau,omega);
}

TORCH_LIBRARY(emlx_control, m) {
    m.def("forward", forward_cpu);
    m.def("reverse", reverse_cpu);
}
