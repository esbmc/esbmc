extern int __VERIFIER_nondet_int(void);
extern void reach_error(void);
int main(void)
{
  int s = 0;
  while (1)
  {
    int unused = __VERIFIER_nondet_int();
    int a[4];
    a[unused & 3] = __VERIFIER_nondet_int();
    if (__VERIFIER_nondet_int())
      s = 1 - s;
    if (s != 0 && s != 1)
      reach_error();
  }
}
