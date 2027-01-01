// k-induction cannot havoc what the call writes, so the inductive step is
// disabled before it starts.
int s;
void step(void)
{
  s++;
}
int main(void)
{
  void (*f)(void) = step;
  for (int i = 0; i < 5; i++)
  {
    f();
    __ESBMC_assert(s != 6, "s is not 6");
  }
  return 0;
}
