extern "C"
{
  typedef int word;

  int next(word x);

  int twice(word x)
  {
    return next(next(x));
  }
}
