/* main never calls h, so Enforce checks h's contract nowhere: the run says
 * SUCCESSFUL although h violates its ensures. It must at least say so. */
int h(int x)
{
  __ESBMC_ensures(__ESBMC_return_value == 0);
  return x;
}

int main(void)
{
  return 0;
}
