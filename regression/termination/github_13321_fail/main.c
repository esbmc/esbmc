/* #13321: i only takes even values, so the loop never ends. Its state
 * repeats after six iterations, which shows it; the never-taken branch
 * must not prove it sooner through ASSUME(skip != 0), which holds in no
 * state. */
int main(void)
{
  int skip = 0, i = 0;
  while (i != 11)
  {
    if (skip)
      continue;
    i = (i + 2) % 12;
  }
  return 0;
}
