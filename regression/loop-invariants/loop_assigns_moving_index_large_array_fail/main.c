/* The body also writes global[9], which most iterations do not name. */
int global[512];

int main()
{
  int i = 0;

  __ESBMC_loop_assigns(i, global[i]);
  __ESBMC_loop_invariant(i >= 0 && i <= 500);
  while (i < 500)
  {
    global[i] = 1;
    global[9] = 2;
    i++;
  }
  return 0;
}
