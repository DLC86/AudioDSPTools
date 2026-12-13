#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "dsp/wav.h"

int main()
{
  // 16-bit mono PCM, 48 kHz, with one silent sample.
  constexpr std::array<unsigned char, 46> wavData{
    'R', 'I', 'F', 'F', 38, 0, 0, 0, 'W', 'A', 'V', 'E',
    'f', 'm', 't', ' ', 16, 0, 0, 0, 1, 0, 1, 0,
    0x80, 0xBB, 0, 0, 0, 0x77, 1, 0, 2, 0, 16, 0,
    'd', 'a', 't', 'a', 2, 0, 0, 0, 0, 0};

  const auto path = std::filesystem::current_path() /
    std::filesystem::u8path("test-ir-\xF0\x9F\x8E\xB8.wav");
  {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(wavData.data()), wavData.size());
    if (!file)
      return 1;
  }

  const auto utf8 = path.u8string();
  const std::string fileName(utf8.begin(), utf8.end());
  std::vector<float> audio;
  double sampleRate = 0.0;
  const auto result = dsp::wav::Load(fileName.c_str(), audio, sampleRate);
  std::filesystem::remove(path);

  if (result != dsp::wav::LoadReturnCode::SUCCESS || audio.size() != 1 || sampleRate != 48000.0)
  {
    std::cerr << "Failed to load a WAV from a Unicode path\n";
    return 1;
  }
}
