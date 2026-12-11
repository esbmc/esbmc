extern int __VERIFIER_nondet_int(void);
/* The exit test is never true, so P is unreachable: a restated P at the head
   would be a reachable bad state for the transition system. */
int main(void)
{
  unsigned int x = 0;
  while (__VERIFIER_nondet_int() | 1)
    x++;
  __ESBMC_assert(x == 12345u, "P");
  return 0;
}
