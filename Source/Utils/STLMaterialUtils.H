
#ifndef ARTEMIS_STL_MATERIAL_UTILS_H_
#define ARTEMIS_STL_MATERIAL_UTILS_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <string>

namespace STLMaterialUtils
{
    void FillMaterialFromSTL(
        amrex::MultiFab& material,
        const amrex::Geometry& geom,
        const std::string& stl_file,
        amrex::Real inside_value,
        amrex::Real outside_value
    );
}

#endif
