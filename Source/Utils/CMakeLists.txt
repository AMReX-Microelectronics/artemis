target_sources(WarpX
  PRIVATE
    Interpolate.cpp
    MPIInitHelpers.cpp
    ParticleUtils.cpp
    RelativeCellPosition.cpp
    WarpXAlgorithmSelection.cpp
    WarpXMovingWindow.cpp
    WarpXTagging.cpp
    WarpXUtil.cpp
    STLMaterialUtils.cpp
    WarpXrocfftUtil.cpp
    WarpXVersion.cpp
    cnpy.cpp
)

add_subdirectory(Logo)
add_subdirectory(Parser)
