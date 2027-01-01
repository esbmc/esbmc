/* The body keeps to the clause in an array past the element-wise cap. */
int global[512];

int main()
{
  int i = 0;

  __ESBMC_loop_assigns(i, global[i]);
  __ESBMC_loop_invariant(i >= 0 && i <= 500);
  while (i < 500)
  {
    global[i] = 1;
    i++;
  }
  return 0;
}
