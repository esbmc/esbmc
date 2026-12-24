int main(void)
{
  _Complex float z = 1.0f + 2.0fi;
  float *p = (float *)&z;
  return p[2] == 0;
}
