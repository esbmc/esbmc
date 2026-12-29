struct S
{
  S()
  {
    int *p = 0;
    if (*p)
      ;
  }
};
S s;
int main() { return 0; }
