int fun( int a )
{
  int f_a = a + 1;
  return f_a;
}

int main()
{
  int x = 0;
  int y = 0;
  int idx;
  __ESBMC_loop_invariant( x == 2 * y );
  __ESBMC_loop_invariant( 0 <= idx );
  __ESBMC_loop_invariant( idx <= 10);
  for ( idx = 0; idx < 10; ++idx )
  {
    x = fun(x)+1;
    ++y;
  }
  __ESBMC_assert( x == 2 * y, "end" );
}
