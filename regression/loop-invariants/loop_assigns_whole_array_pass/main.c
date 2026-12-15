/* `__ESBMC_loop_assigns(buf)` names the whole array: a loop writing any of
 * its elements complies, and an array the clause does not name is held. */
int main()
{
  unsigned char buf[8];
  unsigned char other[8];
  unsigned i;
  other[5] = 9;

  __ESBMC_loop_assigns(i, buf);
  __ESBMC_loop_invariant(i <= 4);
  for (i = 0; i < 4; i++)
    buf[i] = i;

  __ESBMC_assert(other[5] == 9, "an array the clause does not name is held");
  return 0;
}
