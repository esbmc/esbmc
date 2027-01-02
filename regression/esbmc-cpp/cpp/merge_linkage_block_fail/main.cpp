// The body of check(), in the file that comes first, must not get lost.
extern "C"
{
  typedef int word;

  void check(word x);
}

int main()
{
  check(1);
  return 0;
}
