class Instrument:
    def __init__(self, symbol, price):
        self.symbol = symbol
        self.price = price

    def margin_requirement(self):
        raise NotImplementedError

class Equity(Instrument):
    def __init__(self, symbol, price, quantity):
        super().__init__(symbol, price)
        self.quantity = quantity

    def margin_requirement(self):
        return 0.25 * self.quantity * self.price

class Option(Instrument):
    def __init__(self, symbol, price, strike, quantity):
        super().__init__(symbol, price)
        self.strike = strike
        self.quantity = quantity

    def margin_requirement(self):
        return max(self.quantity * (self.price - self.strike),0)


class Future(Instrument):
    def __init__(self,symbol,price,multiplier,quantity,):
        super().__init__(symbol, price)

        self.multiplier = multiplier
        self.quantity = quantity
        self.margin_rate = 0.05


    def margin_requirement(self):

        return self.multiplier * self.price * self.quantity*self.margin_rate


class RiskBook:
    def __init__(self):
        self.instruments = []

    def add(self, instrument):
        self.instruments.append(instrument)
        return self.instruments

    def total_margin(self):
        total_margin=0
        for instrument in self.instruments:
            total_margin += instrument.margin_requirement()
        return total_margin
