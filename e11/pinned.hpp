#pragma once
#include <csetjmp>
#include <cstdio>
#include <png.h>
extern "C" {
#include <jpeglib.h>
}
namespace pinned {
struct JpegError {
  jpeg_error_mgr mgr;
  std::jmp_buf trap;
};
inline void fail(j_common_ptr p) { std::longjmp(reinterpret_cast<JpegError*>(p->err)->trap, 1); }
// Decoder object lives outside the setjmp stack frame.
inline bool jpeg(FILE* f, unsigned char* dst, int h, int w, jpeg_decompress_struct& c,
                 JpegError& err) {
  c.err = jpeg_std_error(&err.mgr);
  err.mgr.error_exit = fail;
  if (setjmp(err.trap)) {
    jpeg_destroy_decompress(&c);
    return false;
  }
  jpeg_create_decompress(&c);
  jpeg_stdio_src(&c, f);
  if (jpeg_read_header(&c, TRUE) != JPEG_HEADER_OK || int(c.image_width) != w ||
      int(c.image_height) != h || c.jpeg_color_space != JCS_YCbCr) {
    jpeg_destroy_decompress(&c);
    return false;
  }
  c.out_color_space = JCS_EXT_BGR;
  c.do_fancy_upsampling = TRUE;
  c.dct_method = JDCT_ISLOW;
  if (!jpeg_start_decompress(&c)) fail((j_common_ptr)&c);
  while (c.output_scanline < c.output_height) {
    unsigned char* rows[16];
    int count = std::min(16, h - int(c.output_scanline));
    for (int i = 0; i < count; i++) rows[i] = dst + (c.output_scanline + i) * w * 3;
    if (!jpeg_read_scanlines(&c, rows, count)) fail((j_common_ptr)&c);
  }
  bool ok = jpeg_finish_decompress(&c) && !err.mgr.num_warnings;
  jpeg_destroy_decompress(&c);
  return ok;
}
inline bool png(FILE* f, unsigned char* dst, int h, int w) {
  png_structp p = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (!p) return false;
  png_infop info = png_create_info_struct(p);
  if (!info) {
    png_destroy_read_struct(&p, nullptr, nullptr);
    return false;
  }
  if (setjmp(png_jmpbuf(p))) {
    png_destroy_read_struct(&p, &info, nullptr);
    return false;
  }
  png_init_io(p, f);
  png_set_user_limits(p, w, h);
  png_set_crc_action(p, PNG_CRC_ERROR_QUIT, PNG_CRC_ERROR_QUIT);
  png_read_info(p, info);
  if (int(png_get_image_width(p, info)) != w || int(png_get_image_height(p, info)) != h ||
      png_get_bit_depth(p, info) != 8 || png_get_color_type(p, info) != PNG_COLOR_TYPE_RGB ||
      png_get_interlace_type(p, info) != PNG_INTERLACE_NONE) {
    png_destroy_read_struct(&p, &info, nullptr);
    return false;
  }
  png_set_bgr(p);
  png_read_update_info(p, info);
  if (png_get_rowbytes(p, info) != size_t(3 * w)) {
    png_destroy_read_struct(&p, &info, nullptr);
    return false;
  }
  for (int i = 0; i < h; i++) png_read_row(p, dst + i * w * 3, nullptr);
  png_read_end(p, nullptr);
  png_destroy_read_struct(&p, &info, nullptr);
  return true;
}
inline void read(const std::string& path, unsigned char* dst, int h, int w) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("input open failed");
  int first = std::fgetc(f);
  std::rewind(f);
  jpeg_decompress_struct c{};
  JpegError err{};
  bool ok = first == 0xff ? jpeg(f, dst, h, w, c, err) : first == 137 && png(f, dst, h, w);
  std::fclose(f);
  if (!ok)
    throw std::runtime_error(
        "Expected 8-bit non-interlaced RGB PNG or YCbCr JPEG of requested size");
}
}  // namespace pinned
