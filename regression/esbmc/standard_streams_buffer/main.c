// The buffer pointers of a stream belong together, as in glibc's FILE: the
// sums below cannot overflow, and there is a character to read before the end.
struct _IO_FILE
{
  int _flags;
  char *_IO_read_ptr, *_IO_read_end, *_IO_read_base;
  char *_IO_write_base, *_IO_write_ptr;
  char *_IO_save_base, *_IO_save_end;
};
extern struct _IO_FILE *stdin;
extern struct _IO_FILE *stdout;

// gnulib's freadahead()
static long ahead(struct _IO_FILE *f)
{
  long saved = 0;
  if (f->_flags & 256)
    saved = f->_IO_save_end - f->_IO_save_base;
  return f->_IO_read_end - f->_IO_read_ptr + saved;
}

int main(void)
{
  __ESBMC_assert(ahead(stdin) >= 0, "characters ahead");
  __ESBMC_assert(
    stdout->_IO_write_ptr - stdout->_IO_write_base >= 0, "characters pending");
  __ESBMC_assert(
    !stdin->_IO_read_ptr == !stdin->_IO_read_end, "a buffer or none");

  if (stdin->_IO_read_ptr < stdin->_IO_read_end)
    return *stdin->_IO_read_ptr == 'x';
  return 0;
}
