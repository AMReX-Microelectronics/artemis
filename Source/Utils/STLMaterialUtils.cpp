
#include "Utils/STLMaterialUtils.H"

#include <AMReX.H>
#include <AMReX_Config.H>
#include <AMReX_Print.H>

#ifdef AMREX_USE_EB
#include <AMReX_EB_STL_utils.H>
#endif

namespace STLMaterialUtils
{
    void FillMaterialFromSTL(
        amrex::MultiFab& material,
        const amrex::Geometry& geom,
        const std::string& stl_file,
        amrex::Real inside_value,
        amrex::Real outside_value
    )
    {
#if AMREX_SPACEDIM != 3
        amrex::Abort("STL material initialization requires 3D.");
#elif defined(AMREX_USE_EB)

        // Load STL triangles
        amrex::STLtools stl;

        stl.read_stl_file(
            stl_file,
            1.0,
            amrex::Array<amrex::Real,3>{0.0, 0.0, 0.0},
            0
        );

        // Crossing parity assigns material values.
        stl.fill(
            material,
            material.nGrowVect(),
            geom,
            outside_value,
            inside_value
        );

        material.FillBoundary(geom.periodicity());

        amrex::Print()
            << "STL material initialized: " << stl_file << "\n"
            << "Minimum value: " << material.min(0) << "\n"
            << "Maximum value: " << material.max(0) << "\n";

#else
        amrex::Abort(
            "STL material initialization requires USE_EB=TRUE."
        );
#endif
    }
}
