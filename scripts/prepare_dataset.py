from datasets import load_dataset

def prepare_data():
    
    dataset = load_dataset("code_search_net", "python", split='train[:1%]')
    
    
    dataset.to_csv("prepared_data.csv")
    
if __name__ == "__main__":
    prepare_data()
