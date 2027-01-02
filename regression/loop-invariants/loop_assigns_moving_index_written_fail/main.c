/* An earlier iteration wrote global[3], though the last one did not. */
int global[8];

int main()
{
  int i = 0;

  __ESBMC_loop_assigns(i, global[i]);
  __ESBMC_loop_invariant(i >= 0 && i <= 7);
  while (i < 7)
  {
    global[i] = 1;
    i++;
  }

  __ESBMC_assert(global[3] == 0, "FALSE: the loop wrote global[3] = 1");
  return 0;
}
