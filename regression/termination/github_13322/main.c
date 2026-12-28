/* #13322: both inner loops start afresh on each pass of the outer one, so
 * the program terminates. The first is always entered at test1, past its
 * head, whose reset drops the state saved on the earlier entry. The second
 * is entered at test2 or by falling into its head, which leaves no one place
 * for a reset, so it gets no check. */
int main(void)
{
  int i, j, n;
  for (n = 0; n < 2; n++)
  {
    i = 0;
    goto test1;
  body1:
    i++;
  test1:
    if (i < 1)
      goto body1;
    j = 0;
    if (n == 0)
      goto test2;
  body2:
    j++;
  test2:
    if (j < 1)
      goto body2;
  }
  return 0;
}
