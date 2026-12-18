#pragma once
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <string>
#include <cstring>
#include <csetjmp>
extern "C" {
#include <jpeglib.h>
}
// Jetson Multimedia API libnvjpeg uses an extended jpeg_decompress_struct.
// Keep this binary separate from libjpeg.so and OpenCV imgcodecs.
class NvJpegInput {
  struct Error {
    jpeg_error_mgr base;
    std::jmp_buf jump;
  };
  static void fail(j_common_ptr c) { std::longjmp(reinterpret_cast<Error*>(c->err)->jump, 1); }
  int h, w, pitch;
  std::vector<unsigned char> input, scratch;
  jpeg_decompress_struct c{};
  Error error{};
  void decode(unsigned char* dst) {
    c = {};
    c.err = jpeg_std_error(&error.base);
    error.base.error_exit = fail;
    if (setjmp(error.jump)) {
      jpeg_destroy_decompress(&c);
      throw std::runtime_error("NVJPEG rejected input");
    }
    jpeg_create_decompress(&c);
    jpeg_mem_src(&c, input.data(), input.size());
    if (jpeg_read_header(&c, TRUE) != JPEG_HEADER_OK || int(c.image_width) != w ||
        int(c.image_height) != h || c.progressive_mode || c.jpeg_color_space != JCS_YCbCr ||
        c.num_components != 3 || c.comp_info[0].h_samp_factor != 2 ||
        c.comp_info[0].v_samp_factor != 2 || c.comp_info[1].h_samp_factor != 1 ||
        c.comp_info[1].v_samp_factor != 1 || c.comp_info[2].h_samp_factor != 1 ||
        c.comp_info[2].v_samp_factor != 1)
      fail((j_common_ptr)&c);
    c.out_color_space = JCS_YCbCr;
    c.raw_data_out = TRUE;
    c.do_fancy_upsampling = FALSE;
    c.do_block_smoothing = FALSE;
    c.dct_method = JDCT_ISLOW;
    if (!jpeg_start_decompress(&c)) fail((j_common_ptr)&c);
    unsigned char* rows[3][16];
    unsigned char** planes[3] = {rows[0], rows[1], rows[2]};
    for (int j = 0; j < 3; j++)
      for (int r = 0; r < 16; r++) rows[j][r] = scratch.data() + (16 * j + r) * pitch;
    for (int y = 0; y < h; y += 16) {
      if (jpeg_read_raw_data(&c, planes, 16) != 16) fail((j_common_ptr)&c);
      for (int j = 0; j < 3; j++) {
        int width = j ? w / 2 : w, off = j ? (w * h + (j - 1) * w * h / 4) : 0;
        for (int r = 0; r < (j ? 8 : 16); r++)
          std::memcpy(dst + off + ((j ? y / 2 : y) + r) * width, rows[j][r], width);
      }
    }
    if (!jpeg_finish_decompress(&c) || error.base.num_warnings) fail((j_common_ptr)&c);
    jpeg_destroy_decompress(&c);
  }

 public:
  NvJpegInput(int height, int width)
      : h(height), w(width), pitch((width + 31) & ~31), scratch(48 * pitch) {
    if (h % 16 || w % 2) throw std::runtime_error("Require complete MCU rows and even width");
  }
  void read(const std::string& path, unsigned char* dst) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto n = file.tellg();
    if (n <= 0 || n > 32 * 1024 * 1024) throw std::runtime_error("Invalid JPEG length");
    input.resize(size_t(n));
    file.seekg(0);
    if (!file.read((char*)input.data(), n)) throw std::runtime_error("Incomplete JPEG");
    decode(dst);
  }
};
