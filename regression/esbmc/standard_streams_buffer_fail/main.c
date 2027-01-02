// What the program read before is unknown, so that characters may be left in
// the buffer.
struct _IO_FILE
{
  int _flags;
  char *_IO_read_ptr, *_IO_read_end;
};
extern struct _IO_FILE *stdin;

int main(void)
{
  __ESBMC_assert(
    stdin->_IO_read_end - stdin->_IO_read_ptr == 0, "nothing ahead");
  return 0;
}
