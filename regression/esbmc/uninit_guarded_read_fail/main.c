int nondet_int(void);

int main(void)
{
  int set = nondet_int();
  int and_rhs, or_rhs, if_true, if_false, twice;
  int a[2];
  if (set)
    and_rhs = or_rhs = if_true = if_false = twice = a[1] = 1;

  int r = !set && and_rhs;
  r += set || or_rhs;
  r += !set ? if_true : 0;
  r += set ? 0 : if_false;
  r += !set && a[1];
  r += (set && twice) + (!set && twice);
  return r;
}
