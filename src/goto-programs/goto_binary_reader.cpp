#include <goto-programs/goto_binary_reader.h>
#include <goto-programs/read_bin_goto_object.h>
#include <goto-programs/read_cbmc_goto_object.h>
#include <goto-programs/goto_functions.h>
#include <util/message/message.h>
#include <boost/iostreams/device/mapped_file.hpp>
#include <boost/iostreams/stream.hpp>
#include <util/irep/irep_input.h>

bool goto_binary_reader::read_goto_binary_array(
  const void *data,
  size_t size,
  contextt &context,
  contextt &ignored,
  goto_functionst *goto_functions)
{
  irep_inputt src({static_cast<const char *>(data), size});
  return read_bin_goto_object(
    src, "", context, ignored, function_set, goto_functions);
}

bool goto_binary_reader::read_goto_binary(
  const std::string &path,
  contextt &context,
  goto_functionst &dest)
{
  boost::iostreams::mapped_file_source file;
  try
  {
    file.open(path);
  }
  catch (...)
  {
    log_error("Cannot map GOTO binary '{}'", path);
    return true;
  }

  // CBMC binaries start with 0x7f 'G' 'B' 'F'. ESBMC binaries start
  // directly with 'G' 'B' 'F'.
  const std::span bytes(file.data(), file.size());
  if (
    bytes.size() >= 4 &&
    is_cbmc_goto_magic(reinterpret_cast<const unsigned char *>(bytes.data())))
  {
    boost::iostreams::stream<boost::iostreams::mapped_file_source> in(file);
    return read_cbmc_goto_object(in, path, context, dest);
  }

  irep_inputt in(bytes);
  return read_bin_goto_object(in, path, context, dest);
}
