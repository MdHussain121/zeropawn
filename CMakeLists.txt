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

# ── pybind11 ─────────────────────────────────────────────────────────
# Resolve a local pybind11 before reaching for the network (ZC-060): an
# offline `pip install .` must not require a git clone. Order: CMake config
# package -> `python -m pybind11 --cmakedir` -> vendored tree -> FetchContent
# (disable the last step with -DZEROPAWN_FETCH_PYBIND11=OFF).
option(ZEROPAWN_FETCH_PYBIND11 "Allow FetchContent to download pybind11 when no local copy exists" ON)
if(ZEROPAWN_BUILD_PYTHON)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            execute_process(
                COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
                OUTPUT_VARIABLE _pybind11_cmakedir
                OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE _pybind11_probe
                ERROR_QUIET
            )
            if(_pybind11_probe EQUAL 0 AND EXISTS "${_pybind11_cmakedir}")
                list(APPEND CMAKE_PREFIX_PATH "${_pybind11_cmakedir}")
                find_package(pybind11 CONFIG QUIET)
            endif()
        endif()
    endif()
    if(NOT pybind11_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cpp/vendor/pybind11/CMakeLists.txt")
        add_subdirectory(cpp/vendor/pybind11)
    endif()
    if(NOT pybind11_FOUND)
        if(NOT ZEROPAWN_FETCH_PYBIND11)
            message(FATAL_ERROR
                "pybind11 not found and ZEROPAWN_FETCH_PYBIND11=OFF. "
                "Install it (pip install pybind11) or provide its CMake config directory.")
        endif()
        include(FetchContent)
        FetchContent_Declare(
            pybind11
            GIT_REPOSITORY https://github.com/pybind/pybind11.git
            GIT_TAG        a2e59f0e7065404b44dfe92a28aca47ba1378dc4 # v2.13.6
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(pybind11)
    endif()
endif()

# ── Subdirectories ───────────────────────────────────────────────────
add_subdirectory(cpp)
