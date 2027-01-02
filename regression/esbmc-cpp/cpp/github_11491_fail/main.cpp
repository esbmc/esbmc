struct elevator_t
{
  bool car_open;
  bool hall_open[4];
};

void do_close_car(elevator_t &elev)
{
  elev.hall_open[1] = true;
  elev.car_open = false;
}

int main()
{
  elevator_t elev;
  elev.car_open = true;
  __ESBMC_loop_invariant(elev.car_open);
  while (true)
    do_close_car(elev);
}
