from gateway.core import process
plain = "Замена кабеля завершена в 17:20."
obf = "За\u200bмена кабеля завершена в 17:20."
print(process(plain, detector=lambda text: ("safe", 0.1, 0.1, {})))
print(process(obf, detector=lambda text: ("safe", 0.1, 0.1, {})))
