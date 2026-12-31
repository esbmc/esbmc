// #4335: (signed char)x == 1 and (signed char)x == 2 never hold together, but
// (signed char)x == 1 and x == 257 do (x == 257), so a truncating cast must
// not be merged with its operand when dropping impossible goals.
int main()
{
  int x;
  int r = 0;
  if ((signed char)x == 1)
    r = 1;
  if (x == 257)
    r = 2;
  if ((signed char)x == 2)
    r = 3;
  return r;
}
