// #12427: --smt-symex-assert read a union member holding an out-of-bounds
// pointer without the pointer's flow, and reported a false failure.
int main()
{
  union
  {
    int *p;
    struct
    {
      int *a;
      long c;
    } s;
  } u;
  int arr[2];
  u.p = arr + 100;
  u.s.c = 4;
  __ESBMC_assert(u.s.a == arr + 100 && u.s.c == 4, "kept");
}
