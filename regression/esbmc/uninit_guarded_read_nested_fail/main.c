int nondet_int(void);

int main(void)
{
  int set = nondet_int();
  int cond, twice;
  if (set)
    twice = 1;

  int r = cond ? 1 : 0;
  r += (!set && twice) + (set && twice);
  return r;
}
