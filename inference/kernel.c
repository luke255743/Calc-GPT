// Independent output rows. Four FP32 dot products per SIMD lane group.
// All v1 input dimensions are multiples of 16. Bias is added in JS.
#include <wasm_simd128.h>
__attribute__((export_name("project")))
void project(float *restrict output, const float *restrict x, const float *restrict w, int rows, int dim) {
    for (int r=0;r<rows;r++) {
        v128_t a=wasm_f32x4_splat(0), b=a, c=a, d=a;
        for (int i=0; i<dim; i+=16) {
            const float *p=w+r*dim+i;
            a=wasm_f32x4_add(a,wasm_f32x4_mul(wasm_v128_load(p),wasm_v128_load(x+i)));
            b=wasm_f32x4_add(b,wasm_f32x4_mul(wasm_v128_load(p+4),wasm_v128_load(x+i+4)));
            c=wasm_f32x4_add(c,wasm_f32x4_mul(wasm_v128_load(p+8),wasm_v128_load(x+i+8)));
            d=wasm_f32x4_add(d,wasm_f32x4_mul(wasm_v128_load(p+12),wasm_v128_load(x+i+12)));
        }
        a=wasm_f32x4_add(wasm_f32x4_add(a,b),wasm_f32x4_add(c,d));
        output[r]=wasm_f32x4_extract_lane(a,0)+wasm_f32x4_extract_lane(a,1)+wasm_f32x4_extract_lane(a,2)+wasm_f32x4_extract_lane(a,3);
    }
}
