struct _IO_FILE
{
  int _flags;
  char *_IO_read_ptr, *_IO_read_end;
  char *_IO_save_base, *_IO_save_end;
};
extern struct _IO_FILE *stdin;

int main(void)
{
  /* The buffer may be used up, and _IO_read_ptr past its end. */
  if (stdin->_IO_read_ptr)
    return *stdin->_IO_read_ptr;
  return 0;
}
