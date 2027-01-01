/* An uninitialised pointer is an input: one witness for each address. */
int main(void)
{
  int x, y;
  int *p;
  __ESBMC_assert(p != &x && p != &y, "pointer");
  return 0;
}
