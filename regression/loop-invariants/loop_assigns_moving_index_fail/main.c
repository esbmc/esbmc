/* Each iteration writes the element after the one the clause names. */
int global[8];

int main()
{
  int i = 0;

  __ESBMC_loop_assigns(i, global[i]);
  __ESBMC_loop_invariant(i >= 0 && i <= 6);
  while (i < 6)
  {
    i++;
    global[i] = i;
  }
  return 0;
}
