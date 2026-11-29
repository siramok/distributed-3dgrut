// CPU-only torch extension: ordered, blended (premultiplied RGBA) image compositing across
// MPI ranks with (layered) IceT. Built lazily by insitu/compositing/setup_icet.py.

#include <torch/extension.h>
#include <pybind11/stl.h>

#include <IceTConfig.h>
#include <IceT.h>
#include <IceTMPI.h>
#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace py = pybind11;

namespace {

// rgba: [H,W,4] float32, CPU, premultiplied
// composite_order: [world_size] int64, CPU, giving MPI rank indices in
//                  front-to-back order for the current view.
// display_rank: rank that should receive the final image.
// viewport: {x, y, w, h} in buffer pixels (x = column, y = row of rgba): the only pixels of rgba
//           that IceT reads; everything outside is treated as transparent. Empty = whole image.
// Returns the composited [H,W,4] image on display_rank and an empty tensor on the other ranks.
torch::Tensor
icet_composite_rgba_ordered(torch::Tensor               rgba,
                            torch::Tensor               composite_order,
                            int                         display_rank,
                            const std::vector<int64_t>& viewport)
{
    TORCH_CHECK(!rgba.is_cuda(),  "[icet_composite_rgba_ordered] rgba tensor must be on CPU");
    TORCH_CHECK(rgba.scalar_type() == torch::kFloat32,
                "[icet_composite_rgba_ordered] rgba must be float32");
    TORCH_CHECK(rgba.dim() == 3 && rgba.size(2) == 4,
                "[icet_composite_rgba_ordered] rgba must have shape [H,W,4]");

    const IceTInt height = static_cast<IceTInt>(rgba.size(0));
    const IceTInt width  = static_cast<IceTInt>(rgba.size(1));

    // composite_order: CPU, 1D int64.
    TORCH_CHECK(!composite_order.is_cuda(),
                "[icet_composite_rgba_ordered] composite_order must be on CPU");
    TORCH_CHECK(composite_order.dim() == 1,
                "[icet_composite_rgba_ordered] composite_order must be 1D");
    TORCH_CHECK(composite_order.scalar_type() == torch::kInt64,
                "[icet_composite_rgba_ordered] composite_order must be int64");

    static bool             initialized = false;
    static IceTCommunicator icet_comm   = ICET_COMM_NULL;
    static IceTContext      icet_ctx    = ICET_NULL;
    static IceTInt          world_rank  = 0;
    static IceTInt          world_size  = 1;

    // Make rgba contiguous before taking raw pointer.
    rgba = rgba.contiguous();

    if (!initialized) {
        int mpi_inited = 0;
        MPI_Initialized(&mpi_inited);
        if (!mpi_inited) {
            throw std::runtime_error(
                "[icet_composite_rgba_ordered] MPI must be initialized before calling this function.");
        }

        int mpi_rank = 0, mpi_sz = 1;
        MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &mpi_sz);
        world_rank = mpi_rank;
        world_size = mpi_sz;

        icet_comm = icetCreateMPICommunicator(MPI_COMM_WORLD);
        icet_ctx  = icetCreateContext(icet_comm);
        icetSetContext(icet_ctx);

        initialized = true;
    }

    // Now that we know world_size, composite_order must match it.
    TORCH_CHECK(composite_order.size(0) == world_size,
                "[icet_composite_rgba_ordered] composite_order length (",
                composite_order.size(0),
                ") must equal MPI world size (",
                world_size,
                ")");

    // Reassert context on every call.
    icetSetContext(icet_ctx);

    // Single logical tile, whole image on display_rank.
    icetPhysicalRenderSize(width, height);
    icetResetTiles();
    icetAddTile(0, 0, width, height, static_cast<IceTInt>(display_rank));

    // Compositing strategy.
    icetStrategy(ICET_STRATEGY_REDUCE);

    // Blended compositing, no depth.
    icetSetColorFormat(ICET_IMAGE_COLOR_RGBA_FLOAT);
    icetSetDepthFormat(ICET_IMAGE_DEPTH_NONE);
    icetCompositeMode(ICET_COMPOSITE_MODE_BLEND);

    // Enable ordered compositing and set the process order.
    icetEnable(ICET_ORDERED_COMPOSITE);

    // Convert composite_order tensor to a std::vector<IceTInt>.
    auto order_tensor = composite_order.to(torch::kCPU).contiguous();
    const auto* order_ptr = order_tensor.data_ptr<int64_t>();

    std::vector<IceTInt> order_vec(static_cast<std::size_t>(world_size));
    {
        // Optional: simple validation that values are in [0, world_size).
        for (IceTInt i = 0; i < world_size; ++i) {
            IceTInt r = static_cast<IceTInt>(order_ptr[i]);
            TORCH_CHECK(r >= 0 && r < world_size,
                        "[icet_composite_rgba_ordered] composite_order[", i,
                        "] = ", r, " is out of range [0, ", world_size, ")");
            order_vec[static_cast<std::size_t>(i)] = r;
        }
    }

    icetCompositeOrder(order_vec.data());

    const IceTFloat* color_buf =
        reinterpret_cast<const IceTFloat*>(rgba.data_ptr<float>());

    // Region of rgba holding this rank's non-transparent pixels (default: full image).
    IceTInt valid_viewport[4] = {0, 0, width, height};
    if (!viewport.empty()) {
        TORCH_CHECK(viewport.size() == 4,
                    "[icet_composite_rgba_ordered] viewport must be {x, y, w, h}");
        TORCH_CHECK(viewport[0] >= 0 && viewport[1] >= 0 && viewport[2] >= 0 && viewport[3] >= 0 &&
                        viewport[0] + viewport[2] <= width && viewport[1] + viewport[3] <= height,
                    "[icet_composite_rgba_ordered] viewport out of the image bounds");
        for (int i = 0; i < 4; ++i) {
            valid_viewport[i] = static_cast<IceTInt>(viewport[i]);
        }
    }

    // Identity projection & modelview matrices (column-major as in OpenGL).
    IceTDouble proj[16];
    IceTDouble modelview[16];
    for (int i = 0; i < 16; ++i) {
        proj[i]      = (i % 5 == 0) ? 1.0 : 0.0;
        modelview[i] = (i % 5 == 0) ? 1.0 : 0.0;
    }

    // Background color (RGBA): black, zero alpha.
    IceTFloat bg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Depth buffer is null: RGBA-only blending.
    IceTImage image = icetCompositeImage(
        static_cast<const IceTVoid*>(color_buf),
        /*depth_buffer*/ nullptr,
        valid_viewport,
        proj,
        modelview,
        bg);

    // Non-display ranks return an empty tensor.
    if (world_rank != display_rank) {
        return torch::empty({0, 0, 4}, torch::dtype(torch::kFloat32).device(torch::kCPU));
    }

    const IceTFloat* comp_color =
        reinterpret_cast<const IceTFloat*>(icetImageGetColorf(image));

    torch::Tensor out_color = torch::empty(
        {height, width, 4}, torch::dtype(torch::kFloat32).device(torch::kCPU));

    std::memcpy(out_color.data_ptr<float>(),
                comp_color,
                sizeof(float) * height * width * 4);

    return out_color;
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("icet_composite_rgba_ordered",
          &icet_composite_rgba_ordered,
          py::arg("rgba"),
          py::arg("composite_order"),
          py::arg("display_rank") = 0,
          py::arg("viewport")     = std::vector<int64_t>{});
}
