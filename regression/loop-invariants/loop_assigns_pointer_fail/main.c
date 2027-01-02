int data[3] = {5, 5, 5};
int changed;

int main(void)
{
  int *p = data;
  int i = 0;
  __ESBMC_loop_invariant(i >= 0 && i <= 3 && p == data + i);
  __ESBMC_loop_assigns(i, p, *p);
  while (i < 3)
  {
    *p = 0;
    p++;
    i++;
    changed = 1;
  }
  __ESBMC_assert(p == data + 3 && changed == 0, "p is past the end");
  return 0;
}
