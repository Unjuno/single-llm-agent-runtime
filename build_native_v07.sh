#!/bin/sh
set -eu
cd "$(dirname "$0")"

# Pointer-only builds require an explicit BLAS function pointer at every call.
# They never silently substitute an implementation for a requested system BLAS.
if [ "${NATIVE_NO_SYSTEM_BLAS:-0}" = 1 ]; then
    ${CXX:-c++} -std=c++17 -O3 -fPIC -shared -fopenmp-simd \
        ${NATIVE_CXXFLAGS:--march=native} -DNATIVE_NO_SYSTEM_BLAS \
        native_v07.cpp -o libnative_v07.so
else
    ${CXX:-c++} -std=c++17 -O3 -fPIC -shared -fopenmp-simd \
        ${NATIVE_CXXFLAGS:--march=native} ${CBLAS_CFLAGS:-${BLAS_CFLAGS:-}} \
        native_v07.cpp ${CBLAS_LIBS:-${BLAS_LDFLAGS:--lblas}} -o libnative_v07.so
fi
