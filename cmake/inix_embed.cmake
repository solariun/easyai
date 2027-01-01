# CMake equivalent of INIx's tools/embed.cpp: files become C++ arrays
# (web/a-b.js -> asset_a_b_js and asset_a_b_js_size, one 0 after the data).
# A script, not a program, so a cross build needs nothing that runs on the
# build machine (the program was compiled for the target and could not run:
# the aarch64 and armhf CI jobs failed on it, 2027-01-01).
# Usage: cmake -DOUT=Assets.h "-DFILES=a.js|b.css" -P cmake/inix_embed.cmake
string(REPLACE "|" ";" files "${FILES}")
if (NOT OUT OR NOT files)
    message(FATAL_ERROR "inix_embed.cmake: -DOUT=<file> and -DFILES=<a|b|c> are required")
endif()
set(text "// Made by cmake/inix_embed.cmake. Do not edit.\n#pragma once\n#include <cstddef>\n")
foreach(f ${files})
    if (NOT EXISTS "${f}")
        message(FATAL_ERROR "inix_embed.cmake: no such file: ${f}")
    endif()
    get_filename_component(name "${f}" NAME)
    string(REGEX REPLACE "[^A-Za-z0-9]" "_" name "${name}")
    file(READ "${f}" hex HEX)
    string(LENGTH "${hex}" hex_len)
    math(EXPR size "${hex_len} / 2")
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
    string(APPEND text "static const unsigned char asset_${name}[] = {${bytes}0};\n"
                       "static const size_t asset_${name}_size = ${size};\n")
endforeach()
file(WRITE "${OUT}" "${text}")
