#pragma once
#include <png.h>

#include <cstdio>
#include <opencv2/core.hpp>
#include <stdexcept>
#include <string>
#include <vector>

// With compression disabled, row filtering wastes CPU and cannot reduce size.
inline void save_png_fast(const std::string& path, const cv::Mat& bgr) {
  if (bgr.type() != CV_8UC3) throw std::runtime_error("requires BGR8");
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot open PNG output");
  png_structp png =
      png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (!png) {
    std::fclose(f);
    throw std::runtime_error("PNG allocation failed");
  }
  png_infop info = png_create_info_struct(png);
  if (!info) {
    png_destroy_write_struct(&png, nullptr);
    std::fclose(f);
    throw std::runtime_error("PNG info failed");
  }
  std::vector<png_bytep> rows(bgr.rows);
  for (int i = 0; i < bgr.rows; i++)
    rows[i] = const_cast<png_bytep>(bgr.ptr(i));
  if (setjmp(png_jmpbuf(png))) {
    png_destroy_write_struct(&png, &info);
    std::fclose(f);
    throw std::runtime_error("PNG encode failed");
  }
  png_init_io(png, f);
  png_set_IHDR(png, info, bgr.cols, bgr.rows, 8, PNG_COLOR_TYPE_RGB,
               PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT,
               PNG_FILTER_TYPE_DEFAULT);
  png_set_compression_level(png, 0);
  png_set_filter(png, PNG_FILTER_TYPE_BASE, PNG_FILTER_NONE);
  png_set_bgr(png);
  png_write_info(png, info);
  png_write_image(png, rows.data());
  png_write_end(png, info);
  png_destroy_write_struct(&png, &info);
  if (std::fclose(f) != 0) throw std::runtime_error("PNG close failed");
}
