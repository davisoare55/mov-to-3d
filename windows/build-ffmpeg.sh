#!/bin/sh
set -eu
# Put LLVM-MinGW 20261215 UCRT macOS universal bin on PATH
tar xf ffmpeg-8.1.4.tar.xz
cd ffmpeg-8.1.4
./configure --arch=x86_64 --target-os=mingw32 --cross-prefix=x86_64-w64-mingw32- --cc=x86_64-w64-mingw32-clang --enable-cross-compile --disable-x86asm --disable-autodetect --disable-network --disable-doc --disable-debug --disable-everything --disable-ffprobe --enable-ffmpeg --enable-protocol=file,pipe --enable-demuxer=mov,matroska,avi --enable-decoder=h264,hevc,mpeg4,mjpeg,prores,vp9,av1,ffv1,rawvideo --enable-parser=h264,hevc,mpeg4video,vp9,av1 --enable-filter=scale,format --enable-encoder=rawvideo --enable-muxer=rawvideo --enable-small
make -j3 ffmpeg.exe
cp ffmpeg.exe ../ffmpeg.exe
