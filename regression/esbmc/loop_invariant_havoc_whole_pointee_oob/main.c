/* The store runs one past the buffer: the havoc of what the loop writes must
 * not hide that. */
static unsigned fill(char *buf)
{
  unsigned i = 0;
  __ESBMC_loop_invariant(i <= 4);
  while (i < 4)
  {
    unsigned k = i + 1;
    buf[k] = 1;
    ++i;
  }
  return i;
}

int main(void)
{
  char b[4] = {0, 0, 0, 0};
  __ESBMC_assert(fill(b) == 4, "the loop runs to the end of the buffer");
  return 0;
}
