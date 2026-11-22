cmake_minimum_required(VERSION 3.18)
project(zeropawn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Export compile_commands.json for tooling
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Enable CTest integration
include(CTest)

# Static-link the C++ runtime on MinGW so .pyd / .exe don't need external DLLs
if(MINGW)
    set(_STATIC_FLAGS "-static-libgcc -static-libstdc++ -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -static-libgcc -static-libstdc++")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${_STATIC_FLAGS}")
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} ${_STATIC_FLAGS}")
    set(CMAKE_MODULE_LINKER_FLAGS "${CMAKE_MODULE_LINKER_FLAGS} ${_STATIC_FLAGS}")
endif()

# Backward-compatibility for legacy option names. The value is dereferenced in
# a message so CMake records the -D flag as used (remediation F-16: a bare
# if(DEFINED ...) check leaves "manually-specified variables were not used"
# warnings under CMake 4). Prefer the ZEROPAWN_* flags in new recipes.
if(DEFINED CHESSRL_BUILD_TESTS)
    if(NOT DEFINED ZEROPAWN_BUILD_TESTS)
        set(ZEROPAWN_BUILD_TESTS ${CHESSRL_BUILD_TESTS} CACHE BOOL "Build C++ tests" FORCE)
        message(STATUS "Legacy flag CHESSRL_BUILD_TESTS=${CHESSRL_BUILD_TESTS} mapped to ZEROPAWN_BUILD_TESTS (use ZEROPAWN_BUILD_TESTS instead)")
    else()
        message(STATUS "Ignoring legacy CHESSRL_BUILD_TESTS=${CHESSRL_BUILD_TESTS}; ZEROPAWN_BUILD_TESTS is set")
    endif()
endif()
if(DEFINED CHESSRL_BUILD_PYTHON)
    if(NOT DEFINED ZEROPAWN_BUILD_PYTHON)
        set(ZEROPAWN_BUILD_PYTHON ${CHESSRL_BUILD_PYTHON} CACHE BOOL "Build pybind11 module" FORCE)
        message(STATUS "Legacy flag CHESSRL_BUILD_PYTHON=${CHESSRL_BUILD_PYTHON} mapped to ZEROPAWN_BUILD_PYTHON (use ZEROPAWN_BUILD_PYTHON instead)")
    else()
        message(STATUS "Ignoring legacy CHESSRL_BUILD_PYTHON=${CHESSRL_BUILD_PYTHON}; ZEROPAWN_BUILD_PYTHON is set")
    endif()
endif()

# ── Options ──────────────────────────────────────────────────────────
option(ZEROPAWN_BUILD_TESTS   "Build C++ tests"          ON)
option(ZEROPAWN_BUILD_PYTHON  "Build pybind11 module"    ON)

# ── Fetch pybind11 ───────────────────────────────────────────────────
if(ZEROPAWN_BUILD_PYTHON)
    include(FetchContent)
    FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG        a2e59f0e7065404b44dfe92a28aca47ba1378dc4 # v2.13.6
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(pybind11)
endif()

# ── Subdirectories ───────────────────────────────────────────────────
add_subdirectory(cpp)
