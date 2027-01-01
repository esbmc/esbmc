/* The elements the clause does not name are held, past the element-wise cap
 * too. */
int global[512];

int main()
{
  int i = 0;
  global[5] = 9;

  __ESBMC_loop_assigns(i, global[3]);
  __ESBMC_loop_invariant(i >= 0 && i <= 4);
  while (i < 4)
  {
    global[3] = i;
    i++;
  }

  __ESBMC_assert(global[5] == 9, "an element the clause does not name is held");
  return 0;
}
