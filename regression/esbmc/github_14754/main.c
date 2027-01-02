struct _IO_FILE
{
  int _flags;
  char *_IO_read_ptr, *_IO_read_end;
  char *_IO_save_base, *_IO_save_end;
  struct _IO_FILE *_chain;
};
extern struct _IO_FILE *stdin;

/* gnulib's freadahead */
int main(void)
{
  long saved = 0;
  if (stdin->_flags & 256)
    saved = stdin->_IO_save_end - stdin->_IO_save_base;
  return stdin->_IO_read_end - stdin->_IO_read_ptr + saved > 0;
}
