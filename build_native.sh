#!/bin/sh
set -eu
cd "$(dirname "$0")"
${CXX:-c++} -std=c++17 -O3 -fPIC -shared -fopenmp-simd ${NATIVE_CXXFLAGS:--march=native} ${CBLAS_CFLAGS:-} native_v06.cpp ${CBLAS_LIBS:--lblas} -o libnative_v06.so
