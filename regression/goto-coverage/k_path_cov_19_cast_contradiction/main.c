// #4335: char and short operands are promoted to int, so the guards read
// `(signed int)c == 1`; c == 1 && c == 2 and s < 0 && s > 10 stay impossible.
int main()
{
  unsigned char c;
  short s;
  int r = 0;
  if (c == 1)
    r = 1;
  if (c == 2)
    r = 2;
  if (s < 0)
    r = 3;
  if (s > 10)
    r = 4;
  return r;
}
