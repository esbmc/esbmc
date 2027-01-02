/* #13321: the branch is never taken, as skip stays 0, so the loop ends
 * after 10 iterations. A no-op-cycle witness ASSUME(skip != 0) holds in
 * no state, which left the inductive step no path. */
int main(void)
{
  int skip = 0, i = 0;
  while (i != 10)
  {
    if (skip)
      continue;
    i++;
  }
  return 0;
}
