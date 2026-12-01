// A partial loop leaves at the bound; a collapsed one never would.
int main(void)
{
  int i = 0;
  while (1)
    i++;
  __ESBMC_assert(0, "reached past the loop");
  return 0;
}
